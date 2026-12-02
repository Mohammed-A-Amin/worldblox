"""Score every emitted replacement on the same older flight, including edge and interior misses."""

from pathlib import Path
import sys, json
import numpy as np
import shapely
import trimesh
from scipy.spatial import cKDTree

from worldblox.campus_building_grade import _world_mesh
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.experiment import mesh_heights
from worldblox.survey import prepare_survey
from research.berkeley.roofer.campus_grade import nonvegetated
from roof_readback import extract


def grade(before, after):
    m = json.loads((after / "manifest.json").read_bytes())
    origin = np.array(m["assembled_origin_east_up_south_m"])
    g = Grid(m["bounds_wsen"])
    scenes = [
        trimesh.load_scene(p / "campus.glb", process=False) for p in [before, after]
    ]
    survey = prepare_survey(g, Path(".cache/worldblox"), source="auto")
    shapes, _, src = load_map(g, Path(".cache/osm"))
    polygons = {fid: poly.buffer(-0.2) for fid, poly, _ in shapes}
    selected = [
        f
        for f in m["features"]
        if any(
            p.get("planar_shell_selection", {}).get("status") == "selected"
            for p in f["pieces"]
        )
    ]
    region = shapely.union_all([polygons[f["id"]] for f in selected])
    a = extract(g, region, "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018", classes=(1, 6))
    a = a[a[:, 3] == a[:, 4], :3]
    tree = cKDTree(a[:, :2])
    rows = []
    for f in selected:
        fid = f["id"]
        poly = polygons[fid]
        bounds = np.array(poly.bounds).reshape(2, 2)
        pts = a[
            tree.query_ball_point(
                bounds.mean(axis=0), np.linalg.norm(bounds[1] - bounds[0]) / 2 + 0.1
            )
        ]
        pts = pts[shapely.contains_xy(poly, *pts[:, :2].T)]
        pts = pts[
            nonvegetated(survey, pts[:, :2])
            & (pts[:, 2] > survey.ground(*pts[:, :2].T) + 2)
        ]
        row = dict(feature=fid, name=f.get("name"), samples=0)
        rows.append(row)
        if not len(pts):
            continue
        _, idx = np.unique(np.floor(pts[:, :2]), axis=0, return_inverse=True)
        bins = np.argsort(idx)
        q = np.array(
            [
                np.median(pts[ids], axis=0)
                for ids in np.split(bins, np.flatnonzero(np.diff(idx[bins])) + 1)
            ]
        )
        z = []
        for scene in scenes:
            names = [
                n
                for n in scene.graph.nodes_geometry
                if "_" + fid + "_" in n and n.endswith("_building")
            ]
            z.append(mesh_heights(_world_mesh(scene, names, origin), q[:, :2]))
        z = np.array(z)
        row["samples"] = len(q)
        edge = shapely.distance(shapely.points(q[:, :2]), poly.boundary) < 1.8
        for label, take in [
            ("all", np.ones(len(q), dtype=bool)),
            ("eaves", edge),
            ("interior", ~edge),
        ]:
            mask = take & np.isfinite(z).all(axis=0)
            err = abs(z[:, mask] - q[mask, 2])
            row[label] = dict(
                common=int(mask.sum()),
                available=int(take.sum()),
                hits=np.isfinite(z[:, take]).sum(axis=1).tolist(),
                abs_sum_m=err.sum(axis=1).tolist(),
                within50cm=(err < 0.5).sum(axis=1).tolist(),
                p90_m=np.quantile(err, 0.9, axis=1).tolist() if err.size else [],
            )
    return rows


if __name__ == "__main__":
    print(json.dumps(grade(*map(Path, sys.argv[1:])), indent=2))
