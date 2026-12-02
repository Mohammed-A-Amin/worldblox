"""Compare earlier-return distances to full exports and check route head clearance."""

from pathlib import Path
import sys, json
import numpy as np
import trimesh
from shapely.geometry import box
from worldblox.grid import Grid
from worldblox.campus_building_grade import _world_mesh


def grade(before, after, regions):
    surveys = [(json.loads((p / "frame.json").read_bytes()), p) for p in regions]
    manifest = json.loads((after / "manifest.json").read_bytes())
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    fits = json.loads((after / "sources.json").read_bytes())["map"][
        "survey_bridge_trial"
    ]
    scenes = [
        trimesh.load_scene(d / "campus.glb", process=False) for d in (before, after)
    ]
    result = []
    cams = []
    for frame, path in surveys:
        fit = fits[frame["feature"]]
        center, axis, cross = map(
            np.array, (frame["center"], frame["axis"], frame["across"])
        )
        plane = np.array(fit["plane"])
        half = frame["length_m"] / 2
        scope = box(*(center - 24), *(center + 24))
        tiles = {
            t.key
            for t in Grid(manifest["bounds_wsen"]).tiles()
            if t.polygon.intersects(scope)
        }
        locals = []
        for scene in scenes:
            chunks = []
            for n in scene.graph.nodes_geometry:
                if n[:7] not in tiles:
                    continue
                mesh = _world_mesh(scene, [n], origin)
                tri = mesh.triangles[:, :, [0, 2]]
                keep = (
                    (tri.min(axis=1) < center + 23) & (tri.max(axis=1) > center - 23)
                ).all(axis=1)
                if keep.any():
                    chunks.append(
                        mesh.submesh([np.flatnonzero(keep)], append=True, repair=False)
                    )
            locals.append(trimesh.util.concatenate(chunks))
        a = np.load(path / "older-surface.npy")
        xy = center + a[:, 0, None] * axis + a[:, 1, None] * cross
        h = a[:, 2] - xy @ plane[:2] - plane[2]
        obs = np.c_[xy[:, 0], a[:, 2], xy[:, 1]]
        for r in fit.get("surveyed_edge_runs", []):
            lo, hi = r["station_m"]
            mask = (
                (a[:, 0] >= lo)
                & (a[:, 0] <= hi)
                & (abs(a[:, 1] - r["lateral_m"]) < 0.35)
                & (abs(h - r["height_m"]) < 0.32)
            )
            points = obs[mask]
            dist = [
                mesh.nearest.on_surface(points)[1] if len(points) else np.array([])
                for mesh in locals
            ]
            result.append(
                dict(
                    feature=frame["feature"],
                    side=r["side"],
                    earlier=len(points),
                    within15cm=[int(sum(d < 0.15)) for d in dist],
                    mean_distance_m=[float(d.mean()) if len(d) else None for d in dist],
                    length_m=hi - lo,
                )
            )
        widths = np.array([-0.4, 0, 0.4]) * frame["map_width_m"]
        for w in widths:
            xy0 = center - (half + 0.7) * axis + w * cross
            xy1 = center + (half + 0.7) * axis + w * cross
            for level in (0.35, 1.65):
                eyes = np.array([[xy0[0], xy0 @ plane[:2] + plane[2] + level, xy0[1]]])
                end = np.array([xy1[0], xy1 @ plane[:2] + plane[2] + level, xy1[1]])
                direction = end - eyes[0]
                length = np.linalg.norm(direction)
                blocked = []
                for mesh in locals:
                    hit, _, _ = mesh.ray.intersects_location(
                        eyes, [direction / length], multiple_hits=False
                    )
                    blocked.append(
                        bool(len(hit) and np.linalg.norm(hit[0] - eyes[0]) < length)
                    )
                result.append(
                    dict(
                        feature=frame["feature"],
                        lateral_m=w,
                        level_m=level,
                        obstruction=blocked,
                    )
                )
        if fit["surface_owner"] == frame["feature"]:
            for sign in (-1, 1):
                eye = center + axis * sign * (half + 2.5)
                target = center + 0.15 * cross
                cams.append(
                    dict(
                        eye=(
                            [eye[0], eye @ plane[:2] + plane[2] + 1.65, eye[1]] - origin
                        ).tolist(),
                        target=(
                            [target[0], target @ plane[:2] + plane[2] + 0.85, target[1]]
                            - origin
                        ).tolist(),
                    )
                )
    (after / "cameras.json").write_text(json.dumps(cams))
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            grade(Path(sys.argv[1]), Path(sys.argv[2]), list(map(Path, sys.argv[3:]))),
            indent=2,
        )
    )
