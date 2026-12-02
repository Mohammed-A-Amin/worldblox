"""Read back entrance depths in paired campus exports and compare available older wall echoes."""

import json
from pathlib import Path
import sys

import numpy as np
import trimesh

from worldblox.campus_building_grade import _world_mesh


def depths(mesh, center, normal, offsets, heights):
    axis = np.array([-normal[1], normal[0]])
    points = center + offsets[:, None] * axis + normal
    eyes = np.c_[points[:, 0], heights, points[:, 1]]
    hits, ids, _ = mesh.ray.intersects_location(
        eyes, np.tile([-normal[0], 0, -normal[1]], (len(eyes), 1)), multiple_hits=False
    )
    values = np.full(len(eyes), np.nan)
    values[ids] = (hits[:, [0, 2]] - center) @ normal
    return values


def run(before, after, inventory):
    manifests = [
        json.loads((p / "manifest.json").read_bytes()) for p in (before, after)
    ]
    origin = np.array(manifests[1]["assembled_origin_east_up_south_m"])
    assert np.array_equal(origin, manifests[0]["assembled_origin_east_up_south_m"])
    scenes = [
        trimesh.load_scene(p / "campus.glb", process=False) for p in (before, after)
    ]
    inventory_meta = json.loads((inventory / "edges.json").read_bytes())
    from hashlib import file_digest

    older_file = inventory / "evaluation_only_lidar.npz"
    with older_file.open("rb") as source:
        assert (
            file_digest(source, "sha256").hexdigest()
            == inventory_meta["flights"]["evaluation_only_lidar"]["cropped_sha256"]
        )
    rows, cameras = [], []
    with np.load(older_file) as held:
        for f in manifests[1]["features"]:
            doors = [
                r
                for piece in f["pieces"]
                for r in piece.get("mapped_access_points", [])
            ]
            if not doors:
                continue
            meshes = [
                _world_mesh(
                    s,
                    [
                        n
                        for n in s.graph.nodes_geometry
                        if "_" + f["id"] + "_" in n and n.endswith("_building")
                    ],
                    origin,
                )
                for s in scenes
            ]
            for door in doors:
                center, n = map(
                    np.array, (door["east_south_m"], door["normal_east_south"])
                )
                width, height, z = (
                    door[k] for k in ("width_m", "height_m", "threshold_elevation_m")
                )
                axis = np.array([-n[1], n[0]])
                offsets = np.array([-0.7, -0.3, 0, 0.3, 0.7]) * width
                model = [
                    depths(m, center, n, offsets, np.full(5, z + height * 0.5))
                    for m in meshes
                ]
                row = dict(
                    node=door["osm_node"],
                    host=f["id"],
                    name=f.get("name"),
                    midheight_depths_m=[
                        [float(v) if np.isfinite(v) else None for v in values]
                        for values in model
                    ],
                    older_points=0,
                )
                for key, e in inventory_meta["features"].items():
                    if (
                        f["id"] not in e.get("members", [e["feature"]])
                        or np.dot(e["outward"], n) < 0.999
                    ):
                        continue
                    a, u = map(np.array, (e["start"], e["axis"]))
                    relative = center - a
                    station = relative @ u
                    if abs(relative @ n) > 0.02 or not 0 <= station <= e["length_m"]:
                        continue
                    st, side, elev, cls, first, last = held[key].T
                    mask = (
                        (abs(st - station) < width / 2)
                        & (elev > z + 0.05)
                        & (elev < z + height - 0.05)
                        & (abs(side) < 1)
                        & ((cls == 6) | ((cls == 1) & (first == 1) & (last == 1)))
                    )
                    if not mask.any():
                        continue
                    xy = (
                        a
                        + st[mask, None] * u
                        + side[mask, None] * np.array(e["outward"])
                    )
                    measured = (xy - center) @ n
                    pred = [
                        depths(m, center, n, (xy - center) @ axis, elev[mask])
                        for m in meshes
                    ]
                    common = np.isfinite(pred).all(axis=0)
                    row.update(
                        older_points=int(common.sum()),
                        error_sums_m=[
                            float(abs(p[common] - measured[common]).sum()) for p in pred
                        ],
                    )
                    break
                if (
                    f.get("name")
                    and len(cameras) < 3
                    and not any(c["host"] == f["id"] for c in cameras)
                ):
                    eye = center + n * 3.6 + axis * 1.1
                    cameras.append(
                        dict(
                            host=f["id"],
                            eye=(np.r_[eye[0], z + 1.6, eye[1]] - origin).tolist(),
                            target=(
                                np.r_[center[0], z + 1, center[1]] - origin
                            ).tolist(),
                        )
                    )
                rows.append(row)
    (after / "cameras.json").write_text(json.dumps(cameras))
    return rows


if __name__ == "__main__":
    print(json.dumps(run(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
