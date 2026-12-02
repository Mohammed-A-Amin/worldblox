"""Require two-flight support, above-ground clearance and contact with the exported shell."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh

from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights


def main():
    directory = Path(__file__).parent
    root = Path("build/campus-bancroft-photo-plane")
    manifest = json.loads((root / "manifest.json").read_bytes())
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    owners = {f["id"]: f["owner"] for f in manifest["features"]}
    scene = trimesh.load_scene(root / "campus.glb", process=False)
    nodes = set(scene.graph.nodes_geometry)
    edges = json.loads(Path("build/wall-observability/edges.json").read_bytes())["features"]
    terrain = {}
    accepted = defaultdict(list)
    views = []
    for row in json.loads((directory / "ledge-transfer.json").read_bytes())["proposals"]:
        g = row["older"]
        if g["occupied_half_metre_bins"] < 4 or g["on"] < 2 * max(1, g["above"], g["below"]):
            continue
        fid, key = row["host"], row["edge"]
        tile = owners.get(fid)
        names = [name for name in nodes if name.startswith(f"{tile}_{fid}_") and name.endswith("_building")]
        if len(names) != 1:
            continue
        host = _world_mesh(scene, names, origin)
        if tile not in terrain:
            terrain[tile] = _world_mesh(scene, [tile + "_ground"], origin)
        edge = edges[key]
        o, a, n = map(np.array, (edge["start"], edge["axis"], edge["outward"]))
        s = np.linspace(row["start_m"], row["end_m"], 1 + int(2 * (row["end_m"] - row["start_m"])))
        xy = o + s[:, None] * a
        floor = mesh_heights(terrain[tile], xy + n * .75)
        z = row["height_m"]
        if not np.isfinite(floor).all() or min(z - floor) < 2:
            continue
        rays = np.c_[xy[:, 0] + n[0] * 2.2, np.full(len(s), z - .06), xy[:, 1] + n[1] * 2.2]
        hits, indices, faces = host.ray.intersects_location(rays, np.tile([-n[0], 0, -n[1]], (len(s), 1)),
                                                           multiple_hits=False)
        if len(indices) != len(s):
            continue
        if max(abs((hits[:, [0, 2]] - xy[indices]) @ n)) > .035:
            continue
        if min(host.face_normals[faces][:, [0, 2]] @ n) < .98:
            continue
        accepted[key].append(row)
        center = xy.mean(axis=0)
        eye = center + n * 9 + a * 3
        ground = mesh_heights(terrain[tile], eye[None])[0]
        if np.isfinite(ground):
            views.append(dict(edge=key, clearance_m=float(z-ground), length_m=float(np.ptp(s)),
                              eye=([eye[0],ground+1.65,eye[1]]-origin).tolist(),
                              target=([center[0],z-.4,center[1]]-origin).tolist()))
    (directory / "ledge-transfer-views.json").write_text(json.dumps(views, indent=2) + "\n")
    print(json.dumps([dict(edge=k, features=v) for k, v in accepted.items()], indent=2))


if __name__ == "__main__":
    main()
