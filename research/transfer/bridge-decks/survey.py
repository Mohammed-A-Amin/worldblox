"""Crop classified bridge and terrain observations in a mapped bridge's own metric frame."""

import json, sys
from pathlib import Path
import numpy as np
from worldblox.grid import Grid
from worldblox.mapdata import load_map

sys.path.append(str(Path(__file__).resolve().parents[1] / "return-roofs"))
from returns_fit import extract


def gather(base, feature, out):
    manifest = json.loads((base / "manifest.json").read_bytes())
    grid = Grid(manifest["bounds_wsen"])
    _, scene, src = load_map(grid, Path(".cache/osm"))
    sources = json.loads((base / "sources.json").read_bytes())
    assert src["responses_sha256"] == sources["map"]["responses_sha256"]
    (f,) = [f for f in scene.features if f.id == feature and f.kind == "bridge"]
    ends = np.array([f.centerline.coords[0], f.centerline.coords[-1]])
    center = ends.mean(axis=0)
    axis = ends[1] - ends[0]
    length = np.linalg.norm(axis)
    axis /= length
    across = np.array([-axis[1], axis[0]])
    if length < f.centerline.length * 0.99:
        raise ValueError("This trial requires a straight span")
    frame = dict(
        feature=feature,
        material=f.material,
        center=center.tolist(),
        axis=axis.tolist(),
        across=across.tolist(),
        length_m=length,
        map_width_m=f.geometry.area / f.centerline.length,
    )
    (out / "frame.json").write_text(json.dumps(frame, indent=2))
    for flight, key in [
        ("CA_AlamedaCo_3_2021", "primary"),
        ("USGS_LPC_CA_NoCAL_Wildfires_B5b_2018", "older"),
    ]:
        for classes, group in [
            ((2, 17), "support"),
            ((17,), "bridge"),
            ((1, 6), "surface"),
        ]:
            pts = extract(grid, f.centerline.buffer(20), flight, classes=classes)
            if group == "surface":
                pts = pts[pts[:, 3] == pts[:, 4]]
            delta = pts[:, :2] - center
            np.save(
                out / f"{key}-{group}.npy",
                np.c_[delta @ axis, delta @ across, pts[:, 2]],
            )


if __name__ == "__main__":
    gather(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
