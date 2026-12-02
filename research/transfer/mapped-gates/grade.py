"""Grade exported geometry near the measured portal against another flight and check its opening."""

from pathlib import Path
import sys, json
import numpy as np
import trimesh
from worldblox.campus_building_grade import _world_mesh


def grade(base, after, data, selection=None):
    m = json.loads((after / "manifest.json").read_bytes())
    origin = np.array(m["assembled_origin_east_up_south_m"])
    trial = json.loads(((selection or after) / "sources.json").read_bytes())["gate_trial"]
    frame = trial["frame"]
    center, axis, cross = map(
        np.array, (frame["center"], frame["axis"], frame["cross"])
    )
    floor = trial["ground_m"]
    left, right = [p["station_m"] for p in trial["piers"]]
    cloud = np.load(data / "older-surface.npy")
    mask = (
        (cloud[:, 0] > left - 1)
        & (cloud[:, 0] < right + 1)
        & (abs(cloud[:, 1]) < 1)
        & (cloud[:, 2] > floor + 1)
        & (cloud[:, 2] < floor + 9)
    )
    held = cloud[mask]
    xy = center + held[:, 0, None] * cross + held[:, 1, None] * axis
    points = np.c_[xy[:, 0], held[:, 2], xy[:, 1]]
    results = []
    # Include neighboring tiles via the complete assembly, and restrict to nearby triangles.
    for folder in (base, after):
        scene = trimesh.load_scene(folder / "campus.glb", process=False)
        parts = []
        for node in scene.graph.nodes_geometry:
            transform, key = scene.graph[node]
            mesh = scene.geometry[key]
            p = (
                trimesh.transform_points(
                    trimesh.bounds.corners(mesh.bounds), transform
                )[:, [0, 2]]
                + origin[[0, 2]]
            )
            if np.any((p.max(axis=0) < center - 19) | (p.min(axis=0) > center + 19)):
                continue
            body = _world_mesh(scene, [node], origin)
            tri = body.triangles[:, :, [0, 2]]
            keep = (
                (tri.min(axis=1) < center + 19) & (tri.max(axis=1) > center - 19)
            ).all(axis=1)
            if keep.any():
                parts.append(
                    body.submesh([np.flatnonzero(keep)], append=True, repair=False)
                )
        local = trimesh.util.concatenate(parts)
        _, dist, _ = local.nearest.on_surface(points)
        # Test walking head clearance through the portal at a range of lateral stations.
        offsets = np.linspace(left + 1.25, right - 1.25, 21)
        starts = center + offsets[:, None] * cross - 2 * axis
        rays = np.c_[starts[:, 0], np.full(len(starts), floor + 1.65), starts[:, 1]]
        hit, idx, _ = local.ray.intersects_location(
            rays, np.tile([axis[0], 0, axis[1]], (len(starts), 1)), multiple_hits=False
        )
        blocked = sum(np.linalg.norm(hit.reshape(-1, 3) - rays[idx], axis=1) < 4)
        results.append(
            dict(
                package=folder.name,
                older_points=len(points),
                median_distance_m=float(np.median(dist)),
                mean_distance_m=float(np.mean(dist)),
                within_25cm=int(sum(dist <= 0.25)),
                blocked_head_height_rays=int(blocked),
                walk_rays=len(starts),
            )
        )
    return results


if __name__ == "__main__":
    print(json.dumps(grade(*map(Path, sys.argv[1:])), indent=2))
