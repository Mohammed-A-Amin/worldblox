"""Add a separately labeled repair for zero-3D-area faces in the frozen locked output."""

import argparse
from hashlib import sha256

import numpy as np
import trimesh
from experiment import OUT, read, write_json


def clean(region):
    root = OUT / "final-surface" / region
    m = read(root / "manifest.json")
    name = "hierarchy_locked"
    candidate = "hierarchy_clean"
    path = root / m["assets"][name]
    if sha256(path.read_bytes()).hexdigest() != m["sha256"][name]:
        raise ValueError("Changed frozen locked geometry")
    source = trimesh.load(path, force="scene", process=False)
    dst = trimesh.Scene()
    for p in m["patches"]:
        entry = p["methods"][name]
        node = entry["node"]
        rec = {"node": None, "triangles": 0, "removed_zero_3d_faces": 0}
        if node:
            transform, geom = source.graph[node]
            orig = source.geometry[geom]
            xyz = trimesh.transform_points(orig.vertices, transform)
            v = xyz[orig.faces]
            keep = (
                np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
                > 1e-12
            )
            rec["removed_zero_3d_faces"] = int((~keep).sum())
            if keep.any():
                mesh = trimesh.Trimesh(xyz, orig.faces[keep], process=False)
                mesh.visual = trimesh.visual.texture.TextureVisuals(
                    material=orig.visual.material
                )
                dst.add_geometry(mesh, node_name=node, geom_name=node)
                rec.update(node=node, triangles=int(keep.sum()))
        p["methods"][candidate] = rec
    f = root / (candidate + ".glb")
    f.write_bytes(dst.export(file_type="glb"))
    m["assets"][candidate] = f.name
    m["sha256"][candidate] = sha256(f.read_bytes()).hexdigest()
    write_json(root / "manifest.json", m)
    print(
        region,
        sum(p["methods"][candidate]["removed_zero_3d_faces"] for p in m["patches"]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("region", choices=("courtyard", "facade"))
    clean(cli.parse_args().region)
