"""Compare two complete exports against the earlier flight at construction-nominated wall intervals."""

from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights


def grade(before, after, inventory, selection=None):
    m = json.loads(((selection or after) / "manifest.json").read_bytes())
    for package in (before, after):
        manifest = json.loads((package / "manifest.json").read_bytes())
        for key in ("bounds_wsen", "assembled_origin_east_up_south_m"):
            if manifest[key] != m[key]:
                raise ValueError(f"Cannot compare packages with different {key}")

    origin = np.array(m["assembled_origin_east_up_south_m"])
    scenes = [
        trimesh.load_scene(p / "campus.glb", process=False) for p in (before, after)
    ]
    receipt = json.loads((inventory / "edges.json").read_bytes())
    edges = receipt["features"]
    with (inventory / "evaluation_only_lidar.npz").open("rb") as source:
        if (
            file_digest(source, "sha256").hexdigest()
            != receipt["flights"]["evaluation_only_lidar"]["cropped_sha256"]
        ):
            raise ValueError("Evaluation flight checksum mismatch")
    held = np.load(inventory / "evaluation_only_lidar.npz")
    terrain = _world_mesh(
        scenes[-1],
        [n for n in scenes[-1].graph.nodes_geometry if n.endswith("_ground")],
        origin,
    )
    rows = []
    camera_candidates = []
    for f in m["features"]:
        records = [
            r for piece in f["pieces"] for r in piece.get("surveyed_wall_bands", [])
        ]
        if not records:
            continue
        meshes = [
            _world_mesh(
                sc,
                [
                    n
                    for n in sc.graph.nodes_geometry
                    if "_" + f["id"] + "_" in n
                    and n.endswith(("_building", "_surveyed_wall_bands"))
                ],
                origin,
            )
            for sc in scenes
        ]
        for r in records:
            key = r["edge"]
            e = edges[key]
            a, u, n = map(np.array, (e["start"], e["axis"], e["outward"]))
            st, side, z, cls, first, last = held[key].T
            mask = (
                (st >= r["start"])
                & (st <= r["end"])
                & (abs(z - r["top_m"]) < 0.30)
                & (abs(side) < 2)
                & ((cls == 6) | ((cls == 1) & (first == 1) & (last == 1)))
            )
            if r.get("orientation") == "vertical":
                mask = (
                    (z >= r["bottom_m"])
                    & (z <= r["top_m"])
                    & (abs(st - (r["start"] + r["end"]) / 2) < 0.30)
                    & (abs(side) < 2)
                    & ((cls == 6) | ((cls == 1) & (first == 1) & (last == 1)))
                )
            pos = a + st[mask, None] * u + 3 * n
            diff = []
            for mesh in meshes:
                eyes = np.c_[pos[:, 0], z[mask], pos[:, 1]]
                d = np.full(len(eyes), np.nan)
                if len(eyes):
                    hit, ids, _ = mesh.ray.intersects_location(
                        eyes,
                        np.tile([-n[0], 0, -n[1]], (len(eyes), 1)),
                        multiple_hits=False,
                    )
                    d[ids] = abs((hit[:, [0, 2]] - a) @ n - side[mask][ids])
                diff.append(d)
            ok = np.isfinite(diff).all(axis=0)
            rows.append(
                dict(
                    feature=f["id"],
                    name=f.get("name"),
                    **r,
                    older=int(mask.sum()),
                    common=int(ok.sum()),
                    absolute_error_sums=[float(d[ok].sum()) for d in diff],
                    within_25cm=[int(sum(d[ok] < 0.25)) for d in diff],
                )
            )
            mid = a + u * (r["start"] + r["end"]) / 2
            eye = mid + n * 8 + u * 2
            grade = mesh_heights(terrain, eye[None, :])[0]
            if not np.isfinite(grade):
                continue
            camera_candidates.append(
                (
                    r["end"] - r["start"],
                    f["id"],
                    r.get("orientation", "horizontal"),
                    dict(
                        eye=(np.r_[eye[0], grade + 1.6, eye[1]] - origin).tolist(),
                        target=(np.r_[mid[0], r["top_m"], mid[1]] - origin).tolist(),
                    ),
                )
            )
    cameras = []
    hosts = set()
    for length, fid, key, camera in sorted(camera_candidates, key=lambda x: -x[0]):
        if fid not in hosts and len(cameras) < 4:
            cameras.append(camera)
            hosts.add(fid)
    upright = [entry for entry in camera_candidates if entry[2] == "vertical"]
    if upright:
        _, fid, _, camera = max(upright, key=lambda item: item[0])
        cameras.append(camera)
        hosts.add(fid)
    if selection is None:
        (after / "cameras.json").write_text(json.dumps(cameras))
    return dict(rows=rows, camera_features=sorted(hosts))


if __name__ == "__main__":
    print(json.dumps(grade(*map(Path, sys.argv[1:])), indent=2))
