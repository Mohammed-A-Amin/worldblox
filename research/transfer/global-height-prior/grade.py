"""Reopen generated roofs and compare relative heights against a separate acquisition."""

import argparse
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from trial import BUILD, HERE

from worldblox.buildings import prepare_building
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


def grade_exports(old, new):
    manifest = json.loads((old / "manifest.json").read_bytes())
    trial = json.loads((new / "trial.json").read_bytes())
    grid = Grid(manifest["bounds_wsen"])
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    scenes = [
        trimesh.load(p / "campus.glb", force="scene", process=False) for p in (old, new)
    ]
    global_survey = prepare_survey(grid, Path(".cache/worldblox"), source="global")
    reference = prepare_survey(grid, Path(".cache/worldblox"), source="alameda")
    polygons = {i: (p, t) for i, p, t in load_map(grid, Path(".cache/osm"))[0]}
    rows = []
    for f in manifest["features"]:
        fid = f["id"]
        if fid not in trial["predicted_height_m"]:
            continue
        poly, tags = polygons[fid]
        w, n, e, s = poly.bounds
        x, z = np.meshgrid(np.arange(np.ceil(w), e, 2), np.arange(np.ceil(n), s, 2))
        xy = np.column_stack((x.ravel(), z.ravel()))
        xy = xy[shapely.contains_xy(poly.buffer(-1), *xy.T)]
        if not len(xy):
            continue
        ref = reference.reference_surface(*xy.T) - reference.reference_ground(*xy.T)
        ground = prepare_building(poly, tags, global_survey).wall_ground
        pred = []
        for scene in scenes:
            idx = f"{f['owner']}_{fid.replace(':', '_')}_0_0_0_building"
            mat, key = scene.graph[idx]
            mesh = scene.geometry[key].copy()
            mesh.apply_transform(mat)
            pred.append(mesh_heights(mesh, xy - origin[[0, 2]]) + origin[1] - ground)
        valid = np.isfinite(ref + pred[0] + pred[1]) & (ref > 2)
        if valid.sum() < 5:
            continue
        rows.append(
            {
                "id": fid,
                "name": f.get("name"),
                "reference_sites": int(valid.sum()),
                "estimated_height_m": trial["predicted_height_m"][fid],
                "median_error_m": [
                    float(np.median(abs(p[valid] - ref[valid]))) for p in pred
                ],
            }
        )
    errors = np.array([r["median_error_m"] for r in rows])
    return {
        "berkeley_graded": len(rows),
        "reference_sites": sum(r["reference_sites"] for r in rows),
        "median_building_error_m": np.median(errors, axis=0).tolist(),
        "p90_building_error_m": np.quantile(errors, 0.9, axis=0).tolist(),
        "better": int((errors[:, 1] < errors[:, 0] - 0.01).sum()),
        "worse": int((errors[:, 1] > errors[:, 0] + 0.01).sum()),
        "buildings": rows,
    }


def main(variant):
    old = Path("build/global-bbox-source-audit/berkeley-painted")
    new = BUILD / f"berkeley-{variant}"
    trial = json.loads((new / "trial.json").read_bytes())
    write_json(
        HERE
        / ("results.json" if variant == "experimental" else "neighbors-results.json"),
        {
            "available_labels": trial["available_labels"],
            "retained_labels": trial["retained_labels"],
            "geographic_folds": trial["geographic_folds"],
            "berkeley_eligible": len(trial["predicted_height_m"]),
            "nairobi_eligible": len(
                json.loads((BUILD / f"nairobi-{variant}/trial.json").read_text())[
                    "predicted_height_m"
                ]
            ),
            **grade_exports(old, new),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant", choices=("experimental", "neighbors"), default="experimental"
    )
    main(parser.parse_args().variant)
