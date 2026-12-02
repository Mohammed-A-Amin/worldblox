"""Screen all mapped bridges in the same bounding box with unchanged primary-flight thresholds."""

from pathlib import Path
import sys, json
import numpy as np
import shapely
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from survey import extract
from replay import fit


def run(package):
    g = Grid(json.loads((package / "manifest.json").read_bytes())["bounds_wsen"])
    _, s, _ = load_map(g, Path(".cache/osm"))
    bridges = [f for f in s.features if f.kind == "bridge"]
    area = shapely.union_all([f.centerline.buffer(20) for f in bridges])
    points = extract(g, area, "CA_AlamedaCo_3_2021", classes=(17,))
    rows = []
    for f in bridges:
        line = f.centerline
        ends = np.array([line.coords[0], line.coords[-1]])
        axis = ends[1] - ends[0]
        length = np.linalg.norm(axis)
        center = ends.mean(axis=0)
        row = dict(
            feature=f.id,
            name=f.tags.get("name"),
            length_m=length,
            default_width_m=f.geometry.area / line.length,
        )
        rows.append(row)
        if length < 0.99 * line.length:
            row["status"] = "curved span"
            continue
        axis /= length
        cross = np.array([-axis[1], axis[0]])
        delta = points[:, :2] - center
        cloud = np.c_[delta @ axis, delta @ cross, points[:, 2]]
        fr = dict(length_m=length, center=center, axis=axis, across=cross)
        try:
            _, plane, result = fit(fr, cloud)
        except (ValueError, IndexError) as exc:
            row["status"] = str(exc)
            continue
        row.update(result, plane=plane, status="candidate")
    return rows


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
