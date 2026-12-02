"""Compare the walking-view host's exported roof against independent, nonvegetated roof cells."""

import json, sys
from pathlib import Path
import numpy as np
import shapely, trimesh
from worldblox.mapdata import load_map
from worldblox.grid import Grid
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.survey import prepare_survey
from research.berkeley.roofer.campus_grade import nonvegetated

sys.path.append(str(Path(__file__).resolve().parents[1] / "return-roofs"))
from returns_fit import extract


def check(fid, folders, native):
    m = json.loads((folders[0] / "manifest.json").read_bytes())
    grid = Grid(m["bounds_wsen"])
    origin = np.array(m["assembled_origin_east_up_south_m"])
    bs, _, src = load_map(grid, Path(".cache/osm"))
    poly = next(p for k, p, _ in bs if k == fid)
    survey = prepare_survey(grid, Path(".cache/worldblox"), source="auto")
    a = extract(
        grid, poly.buffer(-0.2), "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018", classes=(1, 6)
    )
    a = a[(a[:, 3] == a[:, 4]) & (a[:, 2] > survey.ground(*a[:, :2].T) + 2)]
    a = a[nonvegetated(survey, a[:, :2])]
    _, idx = np.unique(np.floor(a[:, :2]), axis=0, return_inverse=True)
    bins = np.argsort(idx)
    q = np.array(
        [
            np.median(a[g, :3], axis=0)
            for g in np.split(bins, np.flatnonzero(np.diff(idx[bins])) + 1)
            if len(g)
        ]
    )
    edge = shapely.distance(shapely.points(q[:, :2]), poly.boundary) < 2
    rows = []
    for path in [*folders, native]:
        if path == native:
            mesh = trimesh.load_mesh(path / "models" / (fid + ".glb"), process=False)
            mesh.apply_translation(origin)
        else:
            scene = trimesh.load_scene(path / "campus.glb", process=False)
            mesh = _world_mesh(
                scene,
                [
                    n
                    for n in scene.graph.nodes_geometry
                    if "_" + fid + "_" in n and n.endswith("_building")
                ],
                origin,
            )
        heights = mesh_heights(mesh, q[:, :2])
        errors = abs(heights - q[:, 2])
        row = dict(package=path.name, triangles=len(mesh.faces))
        for name, mask in [
            ("all", np.isfinite(errors)),
            ("perimeter", edge & np.isfinite(errors)),
        ]:
            r = errors[mask]
            row[name] = dict(
                sites=len(r),
                mean_m=float(r.mean()),
                p90_m=float(np.quantile(r, 0.9)),
                within50cm=int(sum(r < 0.5)),
            )
        rows.append(row)
    return rows


if __name__ == "__main__":
    print(
        json.dumps(
            check(sys.argv[1], [Path(p) for p in sys.argv[2:-1]], Path(sys.argv[-1])),
            indent=2,
        )
    )
