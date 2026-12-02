"""Reduce existing GLBs and preserve an auditable link to the original metric vertices."""

import argparse
import json
import shutil
import subprocess
from base64 import b64encode
from hashlib import sha256, sha512
from time import perf_counter

import numpy as np
import trimesh
from experiment import HERE, OUT, read, write_json

PIN = "2oZqMAcEEiCtXWUjIGtZ71oPx1B0ZxYGTqIKsXB1wzWFhleNsCFxQuUJzgCV706bRcwPWtMGf1odmQvAcqKkIw=="


def simplify(region, *, hierarchy=False):
    stamp = perf_counter()
    fine = "hierarchy" if hierarchy else "relief4"
    prefix = "hierarchy_" if hierarchy else ""
    source = OUT / ("filled" if hierarchy else "relief") / region
    target = OUT / ("final-surface" if hierarchy else "simplified") / region
    target.mkdir(parents=True, exist_ok=True)
    meta = read(source / "manifest.json")
    for k, name in meta["assets"].items():
        if name:
            if sha256((source / name).read_bytes()).hexdigest() != meta["sha256"][k]:
                raise ValueError("Changed F37 reference mesh")
            shutil.copyfile(source / name, target / name)
    package = OUT / "meshopt-tool"
    if (
        b64encode(sha512((package / "source.tgz").read_bytes()).digest()).decode()
        != PIN
    ):
        raise ValueError("Changed meshoptimizer 1.3.0 tarball")
    scene = trimesh.load(source / meta["assets"][fine], force="scene", process=False)
    rows = []
    for p in meta["patches"]:
        node = p["methods"][fine]["node"]
        if not node:
            continue
        tr, geom = scene.graph[node]
        mesh = scene.geometry[geom]
        pos = trimesh.transform_points(mesh.vertices, tr)
        rows.append(
            {
                "key": p["key"],
                "vertices": pos.ravel().tolist(),
                "indices": mesh.faces.ravel().tolist(),
                "target": p["methods"]["relief8"]["triangles"],
            }
        )
    raw = subprocess.run(
        [
            "node",
            str(HERE / "simplify.mjs"),
            str((package / "package/index.js").resolve()),
        ],
        input=json.dumps(rows).encode(),
        check=True,
        stdout=subprocess.PIPE,
    )
    results = json.loads(raw.stdout)
    for mode in ("locked", "unlocked"):
        method = prefix + mode
        reduced = trimesh.Scene()
        for p in meta["patches"]:
            key = p["key"]
            rec = results.get(key, {}).get(
                mode, {"indices": [], "estimated_error_m": 0}
            )
            indices = np.array(rec["indices"], dtype=int)
            desc = {
                "triangles": len(indices) // 3,
                "node": key if len(indices) else None,
                "estimated_error_m": rec["estimated_error_m"],
            }
            p["methods"][method] = desc
            if len(indices):
                tr, geom = scene.graph[key]
                orig = scene.geometry[geom]
                vertices = trimesh.transform_points(orig.vertices, tr)
                use, inverse = np.unique(indices, return_inverse=True)
                mesh = trimesh.Trimesh(
                    vertices[use], inverse.reshape(-1, 3), process=False
                )
                mesh.visual = trimesh.visual.texture.TextureVisuals(
                    material=orig.visual.material
                )
                reduced.add_geometry(mesh, node_name=key, geom_name=key)
        f = target / (method + ".glb")
        f.write_bytes(reduced.export(file_type="glb"))
        meta["assets"][method] = f.name
        meta["sha256"][method] = sha256(f.read_bytes()).hexdigest()
    meta["simplification_input_manifest_sha256"] = sha256(
        (source / "manifest.json").read_bytes()
    ).hexdigest()
    meta["simplify_seconds"] = perf_counter() - stamp
    write_json(target / "manifest.json", meta)
    print(
        region,
        {
            k: sum(p["methods"][k]["triangles"] for p in meta["patches"])
            for k in (fine, "relief8", prefix + "locked", prefix + "unlocked")
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("region", choices=("facade", "courtyard"))
    cli.add_argument("--hierarchy", action="store_true")
    args = cli.parse_args()
    simplify(args.region, hierarchy=args.hierarchy)
