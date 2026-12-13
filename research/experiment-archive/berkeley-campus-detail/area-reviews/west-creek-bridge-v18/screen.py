"""Measure both survey returns and packed floors at mapped West Campus crossings."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from shapely import LineString, Point

from flight_support import load_points
from grade_native_crossings import local_meshes
from benchmark_native import load_place, once
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "ground-photo-campus-v18-verified"
MAP = Path(".cache/osm/a34cccfeb0fa9cfd8466a8b1.json")
FLIGHTS = ("CA_AlamedaCo_3_2021", "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")
BRIDGES = (234529359, 1224670952, 109187418, 109187411, 109187414)


def path_catalog(grid):
    elements = json.loads(MAP.read_bytes())["elements"]
    by_node = {e["id"]: grid.project(e["lon"], e["lat"]) for e in elements if e["type"] == "node"}
    return {e["id"]: LineString([by_node[v] for v in e["nodes"]])
            for e in elements if e["type"] == "way" and e["id"] in BRIDGES}


def support(points, line, cloud):
    tree = cKDTree(cloud[:, :2])
    modes = []
    for site in points:
        z = np.sort(cloud[tree.query_ball_point(site, 0.90), 2])
        branches = np.split(z, np.flatnonzero(np.diff(z) > 0.2) + 1)
        modes.append([[len(g), round(float(np.median(g)), 2)] for g in branches if len(g) >= 2])
    return modes


def main():
    grid = Grid()
    place = once(BASE)
    packed = load_place(place)
    for pid, line in path_catalog(grid).items():
        coords = np.array(line.coords)
        step = np.linspace(0, line.length, int(line.length) + 1)
        points = np.array([line.interpolate(x).coords[0] for x in step])
        cloud_rows = []
        counts = []
        for name in FLIGHTS:
            points_file = HERE / f"{pid}-{name}.npz"
            if points_file.exists():
                blob = np.load(points_file)
                cloud, count = blob["cloud"], int(blob["count"])
            else:
                cloud, count = load_points(grid, line.buffer(9).envelope, name)
                np.savez_compressed(points_file, cloud=cloud, count=count)
            cloud_rows.append(support(points, line, cloud))
            counts.append([name, len(cloud), count])
        middle = np.asarray(line.interpolate(0.5, normalized=True).coords[0])
        meshes = local_meshes(BASE, middle, line.length/2+10, packed=packed)
        elevations = {kind: mesh_heights(meshes[kind], points).tolist() if meshes[kind] else []
                      for kind in ("walking", "ground", "paving", "context")}
        by_station = list(zip(step.tolist(), points.tolist(), *elevations.values(), *cloud_rows, strict=True))
        record = {"way":pid, "columns":["station","east_south",*elevations,*FLIGHTS],
                  "points":coords.tolist(),"flight_counts":counts,"stations":by_station}
        (HERE/f"{pid}.json").write_text(json.dumps(record, indent=2)+"\n")
        print(pid, np.round(coords, 2).tolist(), counts)
        for i in range(0, len(step), 2):
            print(np.round(step[i],2), *(np.round(elevations[k][i],2) for k in elevations), *(c[i] for c in cloud_rows))


if __name__ == "__main__":
    main()
