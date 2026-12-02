"""Flag surveyed roofs that look too low for mapped storey counts; ranking only."""

import sys, json
from pathlib import Path
import numpy as np
import shapely
import trimesh
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.campus_building_grade import _world_mesh
from worldblox.terrain_fit import raster_centers
from worldblox.experiment import mesh_heights


def inspect(package):
    m = json.loads((package / "manifest.json").read_bytes())
    g = Grid(m["bounds_wsen"])
    b, _, _ = load_map(g, Path(".cache/osm"))
    survey = prepare_survey(g, Path(".cache/worldblox"), source="auto")
    sc = trimesh.load_scene(package / "campus.glb", process=False)
    origin = np.array(m["assembled_origin_east_up_south_m"])
    rows = []
    for fid, poly, tags in b:
        levels = tags.get("building:levels", "")
        if (
            not levels.isdigit()
            or int(levels) < 3
            or "building:part" in tags
            or tags.get("location") == "underground"
            or "building:min_level" in tags
        ):
            continue
        names = [
            n
            for n in sc.graph.nodes_geometry
            if "_" + fid + "_" in n and n.endswith("_building")
        ]
        if not names:
            continue
        xy = raster_centers(poly.bounds, 2, (1, 1))
        xy = xy[shapely.contains_xy(poly.buffer(-0.6), *xy.T)]
        if len(xy) < 12:
            continue
        h = mesh_heights(_world_mesh(sc, names, origin), xy) - survey.ground(*xy.T)
        h = h[np.isfinite(h)]
        if len(h) < 12:
            continue
        height = float(np.quantile(h, 0.9))
        lower = 2.4 * int(levels)
        gap = lower - height
        rows.append(
            dict(
                feature=fid,
                name=tags.get("name"),
                levels=int(levels),
                p90_roof_above_terrain_m=height,
                shortfall_m=gap,
                flag=gap > 3,
            )
        )
    return sorted(rows, key=lambda x: -x["shortfall_m"])


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1])), indent=2))
