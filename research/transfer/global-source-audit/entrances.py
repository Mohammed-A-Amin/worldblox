"""Ray-test entrance recesses in both exports and compare Giannini with its registered photos."""

import json
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path("build/global-bbox-source-audit")
RESEARCH = Path("research/berkeley")


def read(path):
    return json.loads(path.read_bytes())


def world(points, reg, fit):
    geo = np.array(points) @ reg["world_axes"] + reg["world_origin"]
    return (
        fit["world_refit_scale"] * geo @ fit["world_refit_rotation"]
        + fit["world_refit_translation"]
    )


def main():
    before, after = ROOT / "berkeley-painted", ROOT / "berkeley-access"
    manifest = read(after / "manifest.json")
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    scenes = [
        trimesh.load(p / "campus.glb", force="scene", process=False)
        for p in (before, after)
    ]
    records = []
    for f in manifest["features"]:
        for k, p in enumerate(f["pieces"]):
            for door in p.get("mapped_access_points", []):
                n = np.array(door["normal_east_south"])
                horizontal = np.array(door["east_south_m"])
                base = (
                    np.array(
                        [horizontal[0], door["threshold_elevation_m"], horizontal[1]]
                    )
                    - origin
                )
                normal = np.array([n[0], 0, n[1]])
                center = base + [0, door["height_m"] / 2, 0]
                name = f"{f['owner']}_{f['id'].replace(':', '_')}_{k}_0_0_building"
                depths = []
                for scene in scenes:
                    matrix, key = scene.graph[name]
                    mesh = scene.geometry[key].copy()
                    mesh.apply_transform(matrix)
                    hit, _, _ = mesh.ray.intersects_location(
                        [center + normal], [-normal], multiple_hits=False
                    )
                    if len(hit) != 1:
                        raise ValueError((name, door["osm_node"]))
                    depths.append(float((center - hit[0]) @ normal))
                records.append(
                    {
                        "building": f["id"],
                        "node": door["osm_node"],
                        "old_new_depth_m": depths,
                    }
                )
                if f["name"] == "Giannini Hall":
                    camera = {
                        "name": f["name"],
                        "eye": (base + normal * 6 + [0, 1.65, 0]).tolist(),
                        "target": center.tolist(),
                    }
                    (after / "cameras.json").write_text(json.dumps([camera]))
                    reg = read(RESEARCH / "giannini-views/construction.json")
                    fit = read(RESEARCH / "giannini-views/toe-fit.json")
                    opening = read(RESEARCH / "giannini-portal/construction.json")[
                        "openings"
                    ]["door"]

                    mouth = world(opening["mouth"], reg, fit)
                    rear = world(opening["rear"], reg, fit)
                    # Bottom two mouth corners give the opening's physical threshold.
                    lower = mouth[mouth[:, 1].argsort()[:2]]
                    sill = lower.mean(axis=0)
                    grade = {
                        "mapped_to_photo_horizontal_distance_m": float(
                            np.linalg.norm(horizontal - sill[[0, 2]])
                        ),
                        "threshold_vertical_difference_m": float(
                            door["threshold_elevation_m"] - sill[1]
                        ),
                        "estimated_width_m": door["width_m"],
                        "photo_mouth_width_m": float(
                            np.linalg.norm(lower[0] - lower[1])
                        ),
                        "estimated_depth_m": door["estimated_depth_m"],
                        "photo_rear_normal_offset_m": float(
                            (mouth.mean(axis=0) - rear.mean(axis=0)) @ normal
                        ),
                    }
    return {
        "buildings": len({r["building"] for r in records}),
        "entrances": len(records),
        "within_2mm_of_requested_depth": sum(
            abs(r["old_new_depth_m"][1] - 0.16) < 0.002 for r in records
        ),
        "giannini_photo_comparison": grade,
        "records": records,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
