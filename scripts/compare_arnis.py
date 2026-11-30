"""Compare Arnis-Roblox's compiled building meshes to a frozen Worldblox roof policy.

Run from the repository root via python -m scripts.compare_arnis. The optional
reader ijson streams Arnis's large manifest a chunk at a time.
"""

import argparse
import base64
import hashlib
import json
import re
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
import trimesh

from worldblox.buildings import roof_heights, shell
from worldblox.experiment import mesh_heights, prepare_cases
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.policy import read_program
from worldblox.survey import prepare_survey


def read_shells(manifest, wanted):
    import ijson

    with manifest.open("rb") as f:
        meta = next(ijson.items(f, "meta", use_float=True))
    shells = {}
    chunks = 0
    all_ids = set()
    with manifest.open("rb") as f:
        for chunk in ijson.items(f, "chunks.item", use_float=True):
            chunks += 1
            for row in chunk["buildings"]:
                key = row["id"]
                if key in all_ids:
                    raise ValueError(
                        f"Duplicate building {key}, assignment is ambiguous"
                    )
                all_ids.add(key)
                if key in wanted and row.get("shellMesh"):
                    shells[key] = chunk["originStuds"], row
    return meta, shells, chunks, len(all_ids)


def registered_shell(row, origin, grid, meters_per_stud, ground_m):
    # Reverse Mercator::project in arbx_geo before moving to our local tangent grid.
    west, south, east, north = grid.bounds
    radius = 6378137
    center_lon = np.deg2rad((west + east) / 2)
    center_north = np.arcsinh(np.tan(np.deg2rad((north + south) / 2)))
    raw = row["shellMesh"]
    v = (
        np.frombuffer(base64.b64decode(raw["verticesB64"]), "<f4")
        .reshape(-1, 3)
        .astype(float)
    )
    faces = np.frombuffer(base64.b64decode(raw["trianglesB64"]), "<u4").reshape(-1, 3)
    if len(v) != raw["vertexCount"] or len(faces) != raw["triangleCount"]:
        raise ValueError(f"Mesh counts do not match for {row['id']}")
    lon = np.rad2deg(center_lon + (v[:, 0] + origin["x"]) * meters_per_stud / radius)
    lat = np.rad2deg(
        np.arctan(
            np.sinh(center_north - (v[:, 2] + origin["z"]) * meters_per_stud / radius)
        )
    )
    x, z = grid.project(lon, lat)
    # Give the upstream mesh the same observed external ground datum. Retain
    # modeled shell relief and the tagged support height of any elevated part.
    y = (
        ground_m
        + (v[:, 1] - v[:, 1].min() + (row.get("minHeight") or 0)) * meters_per_stud
    )
    return trimesh.Trimesh(np.column_stack((x, y, z)), faces, process=False)


def double_sided_heights(mesh, positions):
    # Compare physical first hits from above for both file formats regardless
    # of whether a renderer would cull the upward or downward triangle winding.
    normal = mesh_heights(mesh, positions)
    mesh.invert()
    reverse = mesh_heights(mesh, positions)
    return np.fmax(normal, reverse)


def summarize(rows):
    refs = np.concatenate([r[1] for r in rows])
    arnis = np.concatenate([r[2] for r in rows])
    ours = np.concatenate([r[3] for r in rows])
    shared = np.isfinite(arnis) & np.isfinite(ours)
    stats = {
        "buildings": len(rows),
        "target_positions": len(refs),
        "paired_hits": int(shared.sum()),
        "arnis_hits": int(np.isfinite(arnis).sum()),
        "worldblox_hits": int(np.isfinite(ours).sum()),
    }
    for label, values in [("arnis", arnis), ("worldblox", ours)]:
        d = np.abs(values[shared] - refs[shared])
        stats[label + "_paired_median_abs_m"] = float(np.median(d)) if len(d) else None
        stats[label + "_paired_p90_abs_m"] = (
            float(np.quantile(d, 0.9)) if len(d) else None
        )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--cache", default=Path(".cache"), type=Path)
    parser.add_argument("--experiment", default=Path("build/experiment"), type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    split = json.loads((args.experiment / "split.json").read_text())
    frozen = (args.experiment / "frozen_policy.json").read_bytes()
    policy = read_program(json.loads(frozen))
    grid = Grid()
    features, _, source = load_map(grid, args.cache / "osm")
    survey = prepare_survey(grid, args.cache / "worldblox")
    _, locked = prepare_cases(features, survey)
    actual = {
        "map": source["responses_sha256"],
        "survey": survey.provenance["primary_lidar"]["snapshot_manifest_sha256"],
    }
    if (
        actual != split["source_snapshot"]
        or [c.feature_id for c in locked] != split["locked"]
    ):
        raise ValueError(
            "Inputs or whole-building holdout differ from frozen experiment"
        )
    keys = {
        c.feature_id: "osm_" + re.fullmatch(r"[wr](\d+)(?:[.:]\d+)*", c.feature_id)[1]
        for c in locked
    }
    meta, shells, chunks, building_count = read_shells(
        args.manifest, set(keys.values())
    )
    bounds = meta["bbox"]
    if not np.allclose(
        grid.bounds,
        [bounds[k] for k in ("minLon", "minLat", "maxLon", "maxLat")],
        rtol=0,
        atol=1e-7,
    ):
        raise ValueError("Arnis manifest used different bounds")
    rows = []
    cohorts = defaultdict(list)
    by_building = {}
    for case in locked:
        k = keys[case.feature_id]
        upstream = np.full(len(case.targets_xy), np.nan)
        if k in shells:
            origin, row = shells[k]
            mesh = registered_shell(
                row, origin, grid, meta["metersPerStud"], case.building.wall_ground
            )
            upstream = double_sided_heights(mesh, case.targets_xy)
        heights, _, _ = roof_heights(case.building, policy, case.train_mask)
        ours = shell(case.building, heights)
        restored = trimesh.load(
            BytesIO(ours.export(file_type="glb")),
            file_type="glb",
            force="mesh",
            process=False,
        )
        observations = (
            case.feature_id,
            case.targets_z,
            upstream,
            double_sided_heights(restored, case.targets_xy),
        )
        rows.append(observations)
        cohorts[case.reference].append(observations)
        by_building[case.feature_id] = dict(
            arnis_id=k,
            shell_in_manifest=k in shells,
            reference=case.reference,
            **summarize([observations]),
        )
    with args.manifest.open("rb") as f:
        manifest_hash = hashlib.file_digest(f, "sha256").hexdigest()
    report = {
        "method": "Vertical double-sided first hits on decoded Arnis shellMesh and reloaded Worldblox GLB. "
        "Arnis building bases aligned to Worldblox ground, retaining minHeight. Errors are absolute "
        "vertical discrepancies on the intersection of shell hits against airborne surface proxies; "
        "height only, unscored points and unmatched IDs remain in coverage denominators.",
        "source_snapshot": actual,
        "arnis_meta": meta,
        "arnis_manifest_sha256": manifest_hash,
        "arnis_chunks": chunks,
        "arnis_building_ids": building_count,
        "frozen_policy": policy.name,
        "policy_sha256": hashlib.sha256(frozen).hexdigest(),
        "all": summarize(rows),
        "by_reference": {k: summarize(v) for k, v in cohorts.items()},
        "per_building": by_building,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["by_reference"], indent=2))
    print(json.dumps(report["all"], indent=2))


if __name__ == "__main__":
    main()
