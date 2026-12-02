"""Use solid subtraction to close each window pocket and preserve roof atlas coordinates."""

import argparse
from collections import defaultdict
from pathlib import Path

import manifold3d as mf
import numpy as np
import trimesh
from generate import read_glb, sha, wire_glb, write_json
from recess import accessor, primitive, put


def solidity(properties, faces):
    mesh = mf.Mesh(
        np.ascontiguousarray(properties, dtype=np.float32),
        np.array(faces, dtype=np.uint32, order="C", copy=True),
    )
    mesh.merge()
    return mf.Manifold(mesh)


def main(frame, carved, target):
    if target.exists():
        raise ValueError("Choose fresh output")
    base, src = read_glb(frame / "campus.glb")
    tree, raw = read_glb(carved / "campus.glb")
    blob = bytearray(raw)
    before = {x["name"]: x for x in base["nodes"]}
    after = {x["name"]: x for x in tree["nodes"]}
    grouped = defaultdict(list)
    for name in before:
        if name.startswith("bays_"):
            grouped[name[5:].rsplit("_", 1)[0]].append(name)
    receipt = []
    for name, node in before.items():
        fid = name[8 : -len("_0_0_0_building")]
        if not name.endswith("_0_0_0_building") or fid not in grouped:
            continue
        old = primitive(base, node)
        out = primitive(tree, after[name])
        if old == out:
            continue
        ap = old["attributes"]
        pos = accessor(base, src, ap["POSITION"])
        uv = accessor(base, src, ap["TEXCOORD_0"])
        faces = accessor(base, src, old["indices"]).reshape(-1, 3)
        host = solidity(np.column_stack((pos, uv)), faces)
        shift = np.array(node["matrix"]).reshape(4, 4).T[:3, 3]
        starts = []
        indices = []
        for part in grouped[fid]:
            bp = primitive(base, before[part])
            oldglass = accessor(base, src, bp["attributes"]["POSITION"]).reshape(
                -1, 48, 3
            )
            curr = accessor(
                tree, raw, primitive(tree, after[part])["attributes"]["POSITION"]
            ).reshape(-1, 48, 3)
            triangles = accessor(base, src, bp["indices"]).reshape(-1, 72, 3)
            for i in np.flatnonzero(
                np.linalg.norm(oldglass[:, 0] - curr[:, 0], axis=1) > 0.1
            ):
                box = oldglass[i, :8].astype(float)
                n = box[1] - box[0]
                n /= np.linalg.norm(n)
                # Exact boolean pocket reaches slightly behind the 16 cm inset pane.
                box[::2] -= n * 0.22
                box[1::2] += n * 0.025
                indices.append(triangles[i, :12] - 48 * i + len(starts) * 8)
                starts.append(box - shift)
        if not starts:
            continue
        # All side triangles of an ordinary shell share its constant base-color atlas swatch.
        delta = pos[faces[:, 1]] - pos[faces[:, 0]]
        normals = np.cross(delta, pos[faces[:, 2]] - pos[faces[:, 0]])
        select = abs(normals[:, 1]) < 1e-8
        wall_uv = uv[faces[select, 0]]
        if np.ptp(wall_uv, axis=0).max() > 1e-5:
            raise ValueError("Nonconstant wall material")
        verts = np.concatenate(starts)
        cutter = solidity(
            np.column_stack((verts, np.tile(wall_uv[0], (len(verts), 1)))),
            np.concatenate(indices),
        )
        carved_solid = host - cutter
        output = carved_solid.to_mesh()
        props = output.vert_properties
        tri = output.tri_verts
        m = trimesh.Trimesh(props[:, :3], tri, process=True)
        good = (
            host.status() == mf.Error.NoError
            and cutter.status() == mf.Error.NoError
            and carved_solid.status() == mf.Error.NoError
            and 0 < len(tri) <= 20000
            and m.is_volume
            and m.is_watertight
            and m.is_winding_consistent
            and not (m.area_faces < 1e-12).any()
        )
        if good:
            out["attributes"]["POSITION"] = put(tree, blob, props[:, :3], "VEC3")
            out["attributes"]["TEXCOORD_0"] = put(tree, blob, props[:, 3:5], "VEC2")
            out["indices"] = put(tree, blob, tri.ravel(), "SCALAR")
        else:
            # The carved file extends the original buffers, preserving all original accessors.
            out.update(old)
            for part in grouped[fid]:
                primitive(tree, after[part])["attributes"]["POSITION"] = primitive(
                    base, before[part]
                )["attributes"]["POSITION"]
        receipt.append(
            {
                "id": fid,
                "proposed": len(starts),
                "closed": bool(good),
                "faces": len(tri),
            }
        )
    tree["buffers"][0]["byteLength"] = len(blob)
    target.mkdir(parents=True)
    (target / "campus.glb").write_bytes(wire_glb(tree, blob))
    write_json(
        target / "solid.json",
        {"source": sha((carved / "campus.glb").read_bytes()), "buildings": receipt},
    )
    print(
        "closed pocket hosts",
        sum(x["closed"] for x in receipt),
        "of",
        len(receipt),
        "pockets",
        sum(x["proposed"] for x in receipt if x["closed"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("frame", type=Path)
    p.add_argument("carved", type=Path)
    p.add_argument("target", type=Path)
    a = p.parse_args()
    main(a.frame, a.carved, a.target)
