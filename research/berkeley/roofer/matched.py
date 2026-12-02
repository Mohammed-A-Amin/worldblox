"""Grade different native input packages on the exact same physical roof observations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh

from research.berkeley.roofer.campus_grade import nonvegetated
from worldblox.buildings import _lattice
from worldblox.campus_building_grade import _world_mesh, feature_nodes
from worldblox.experiment import mesh_heights
from worldblox.export import MAX_TRIANGLES, write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


def measure(folders, region, report, cache, assemblies=()):
    def read(p):
        return json.loads(p.read_bytes())

    info = read(region / "manifest.json")
    ref = read(report)
    placement = read(region / "with-south-hall.json")
    baseline = region / "with-south-hall.glb"
    if (
        hashlib.sha256(baseline.read_bytes()).hexdigest() != ref["assembly_sha256"]
        or placement["output_sha256"] != ref["assembly_sha256"]
    ):
        raise ValueError("Changed baseline assembly")
    scene = trimesh.load(baseline, force="scene", process=False, skip_materials=True)
    groups = feature_nodes(scene, info["features"], placement)
    refs = {r["id"]: r["independent_roof"] for r in ref["features"]}
    origin = np.array(info["assembled_origin_east_up_south_m"])
    grid = Grid(info["bounds_wsen"], info["tile_size_m"])
    survey = prepare_survey(grid, cache / "worldblox")
    feats, _, osm = load_map(grid, cache / "osm")
    polys = {i: p.intersection(grid.polygon) for i, p, _ in feats}
    sources = {}
    for folder in folders:
        a = read(folder / "run.json")
        if (
            a["construction_snapshot"]
            != {
                "map": osm["responses_sha256"],
                "survey": survey.provenance["primary_lidar"][
                    "snapshot_manifest_sha256"
                ],
            }
            or a["imagery_sha256"] != survey.provenance["naip"]["sha256"]
        ):
            raise ValueError("Construction source drift")
        np.testing.assert_array_equal(a["origin"], origin)
        sources[a["mode"]] = folder, a
    if len(sources) != len(folders):
        raise ValueError("Duplicate native package")
    extra = {}
    hashes = {}
    for name, path in assemblies:
        if name in sources or name in extra or name == "worldblox":
            raise ValueError("Duplicate candidate name")
        hashes[name] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        other = trimesh.load(path, force="scene", process=False, skip_materials=True)
        owners = feature_nodes(other, info["features"], placement)
        if any(set(owners[i]) != set(names) for i, names in groups.items()):
            raise ValueError("Different generation region or building inventory")
        extra[name] = other
    rows = []
    for ident, g in sorted(refs.items()):
        if ident == placement["feature_id"] or "lattice_spacing_m" not in g:
            continue
        poly = polys[ident]
        xy = _lattice(poly, g["lattice_spacing_m"])
        truth = survey.reference_surface(*xy.T) - g["older_minus_primary_ground_m"]
        use = (
            np.isfinite(truth)
            & shapely.contains_xy(poly.buffer(-1), *xy.T)
            & nonvegetated(survey, xy)
            & (truth > survey.ground(*xy.T) + 1.4)
        )
        xy, truth = xy[use], truth[use]
        baseline_mesh = _world_mesh(scene, groups[ident], origin)
        base = mesh_heights(baseline_mesh, xy)
        candidates = {"worldblox": base}
        for tag, (folder, a) in sources.items():
            r = a["features"][ident]
            if r["status"] == "exported" and r["triangles"] <= MAX_TRIANGLES:
                filename = folder / "models" / (ident + ".glb")
                if hashlib.sha256(filename.read_bytes()).hexdigest() != r["sha256"]:
                    raise ValueError("Changed candidate")
                model = trimesh.load(filename, force="mesh", process=False)
                model.apply_translation(origin)
                candidates[tag] = mesh_heights(model, xy)
            else:
                candidates[tag] = base
        for tag, other in extra.items():
            candidates[tag] = mesh_heights(
                _world_mesh(other, groups[ident], origin), xy
            )
        keep = np.stack([np.isfinite(v) for v in candidates.values()]).all(axis=0)
        row = {
            "id": ident,
            "eligible": len(xy),
            "common": int(keep.sum()),
            "hits": {k: int(np.isfinite(v).sum()) for k, v in candidates.items()},
        }
        if keep.sum() >= 20:
            row["p90_m"] = {
                k: float(np.quantile(abs(v[keep] - truth[keep]), 0.9))
                for k, v in candidates.items()
            }
        rows.append(row)
    keys = ["worldblox", *sources, *extra]
    scored = [r for r in rows if "p90_m" in r]
    if extra:
        for r in scored:
            e = r["p90_m"]
            r["oracle_winner"] = min(e, key=e.get)
            e["oracle"] = e[r["oracle_winner"]]
        oracle = {
            "oracle_mean_per_building_p90_m": float(
                np.mean([r["p90_m"]["oracle"] for r in scored])
            ),
            "above_2m_even_with_oracle": [
                r["id"] for r in scored if r["p90_m"]["oracle"] > 2
            ],
            "extra_assembly_sha256": hashes,
        }
    else:
        oracle = {}
    return {
        **oracle,
        "baseline_sha256": ref["assembly_sha256"],
        "evaluation_snapshot": survey.provenance["evaluation_only_lidar"][
            "snapshot_manifest_sha256"
        ],
        "results": {
            "eligible_sites": sum(r["eligible"] for r in rows),
            "common_sites": sum(r["common"] for r in rows),
            "measured_features": len(scored),
            "all_features_with_reference_lattice": len(rows),
            "hits": {k: sum(r["hits"][k] for r in rows) for k in keys},
            "mean_building_p90_m": {
                k: float(np.mean([r["p90_m"][k] for r in scored])) for k in keys
            },
            "over_2m": {k: sum(r["p90_m"][k] > 2 for r in scored) for k in keys},
        },
        "features": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--region", type=Path, default=Path("build/berkeley-fitted-terrain"))
    p.add_argument(
        "--report",
        type=Path,
        default=Path("build/berkeley-fit-with-landmark-review/buildings.json"),
    )
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--assembly", nargs=2, default=[], action="append", metavar=("NAME", "GLB")
    )
    a = p.parse_args()
    r = measure(a.folders, a.region, a.report, a.cache, a.assembly)
    write_json(a.output, r)
    print(r["results"])
