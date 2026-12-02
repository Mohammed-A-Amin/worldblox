"""Select the supplemental evaluator using source geometry and released poses only."""

import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon, box

from select_openings import ETH, cameras, project
from fit import DATA

ROOT = Path(__file__).resolve().parent
SEEN = {286, 287, 289, 290, 291, 292, 293, 294, 300, 301, 302, 303, 304, 305, 306, 307}


def run():
    names = [
        p.name
        for p in sorted((DATA / "images/dslr_images_undistorted").glob("*.JPG"))
        if int(p.stem[4:]) not in SEEN
    ]
    cam = cameras(names, {k: [1000, 666] for k in names})
    source = json.loads((ETH / "opposite-selective-geometry.json").read_bytes())
    frame = box(0, 0, 1000, 666)
    rows = []
    for name in names:
        visibility = []
        for op in source["openings"]:
            uv, depths = project(cam[name]["P"], np.array(op["corners_m"]))
            if min(depths) <= 0:
                continue
            poly = Polygon(uv)
            inside = frame.intersection(poly).area
            if inside >= 150 and poly.area:
                visibility.append(inside / poly.area)
        rows.append(
            {
                "name": name,
                "full": sum(x >= 0.90 for x in visibility),
                "partial": sum(x >= 0.30 for x in visibility),
            }
        )
    return sorted(rows, key=lambda r: (-r["full"], -r["partial"], r["name"]))


if __name__ == "__main__":
    rows = run()
    (ROOT / "camera-selection.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(rows[:4])
