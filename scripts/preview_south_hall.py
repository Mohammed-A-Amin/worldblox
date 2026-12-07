"""Pack the local South Hall GLB for the Studio edit-mode Luau builder."""

import argparse
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from worldblox.studio import folder, put, put_bytes, texture_sources


def pack_glb(source, destination, *, preview=None):
    with source.open("rb") as file:
        decoded = trimesh.exchange.gltf.load_glb(file, process=False)
    scene = trimesh.load_scene(decoded, process=False)
    root = ET.Element("roblox", version="4")
    storage = folder(root, "ServerStorage", "ServerStorage")
    payload = folder(storage, "Folder", "SouthHallPreviewData")
    mesh_data = folder(payload, "Folder", "Geometry")
    image_data = folder(payload, "Folder", "Images")
    meta = {
        "sha256": hashlib.file_digest(source.open("rb"), "sha256").hexdigest(),
        "images": {},
        "materials": {},
        "meshes": [],
        "bounds": (np.asarray(scene.bounds) / 0.28).tolist(),
    }
    if preview:
        meta.update(preview)
    for n, node in enumerate(scene.graph.nodes_geometry):
        matrix, gname = scene.graph[node]
        m = scene.geometry[gname].copy()
        m.apply_transform(matrix)
        has_colors = m.visual.kind == "vertex"
        if has_colors:
            mat_name = None
        elif m.visual.kind == "texture":
            mat = m.visual.material
            mat_name = mat.name or f"material_{n}"
            if mat_name not in meta["materials"]:
                maps = {}
                for role, im in texture_sources(mat):
                    rgba = im.tobytes()
                    digest = hashlib.sha256(bytes(str(im.size), "ascii") + rgba).hexdigest()
                    if digest not in meta["images"]:
                        meta["images"][digest] = list(im.size)
                        put_bytes(image_data, digest, rgba)
                    maps[role] = digest
                meta["materials"][mat_name] = maps
        else:
            raise ValueError(f"{node} has unsupported visual attributes")
        center = m.bounds.mean(axis=0) / 0.28
        verts = np.asarray(m.vertices) / 0.28 - center
        # An absent glTF NORMAL requests flat shading at each triangle corner.
        # Reading trimesh.vertex_normals here would silently smooth sharp edges.
        authored = decoded["geometry"][gname].get("vertex_normals")
        if authored is None:
            normals = np.array(m.face_normals)
            normals[np.linalg.norm(normals, axis=1) < 1e-12] = (0, 1, 0)
            normal_indices = np.broadcast_to(np.arange(len(m.faces))[:, None], m.faces.shape)
        else:
            normals = trimesh.util.unitize(np.asarray(authored) @ np.linalg.inv(matrix[:3, :3]))
            normal_indices = m.faces
        if (
            not np.isfinite(normals).all()
            or np.min(np.linalg.norm(normals, axis=1)) < 0.9
        ):
            raise ValueError(f"{node} has an invalid vertex normal")
        texcoords = (
            m.visual.uv.copy()
            if not has_colors and m.visual.uv is not None
            else np.full((len(verts), 2), 0.5)
        )
        texcoords[:, 1] = 1 - texcoords[:, 1]
        tables = []
        indices = []
        sizes = []
        for a, corners in ((verts, m.faces), (normals, normal_indices), (texcoords, m.faces)):
            values, inv = np.unique(a.astype("<f4"), axis=0, return_inverse=True)
            if len(values) > 65535:
                raise ValueError(f"{node} exceeds the preview attribute-table limit")
            tables.append(values.tobytes())
            indices.append(inv[corners].astype("<u2"))
            sizes.append(len(values))
        if has_colors:
            values, inv = np.unique(m.visual.vertex_colors,axis=0,return_inverse=True)
            tables.append(values.astype("u1").tobytes())
            indices.append(inv[m.faces].astype("<u2"))
            sizes.append(len(values))
        # Each triangle corner references independent position, normal and UV tables.
        tables.append(np.stack(indices, axis=2).astype("<u2").tobytes())
        key = f"mesh_{n:03}"
        put_bytes(mesh_data, key, b"".join(tables))
        meta["meshes"].append(
            {
                "name": node,
                "key": key,
                "center": center.tolist(),
                "counts": sizes,
                "faces": len(m.faces),
                "material": mat_name,
            }
        )
    put(payload, "manifest", json.dumps(meta, separators=(",", ":")))
    destination.parent.mkdir(exist_ok=True, parents=True)
    ET.ElementTree(root).write(destination, encoding="utf-8", xml_declaration=True)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    output = args.output_directory
    place = output / "South Hall - Worldblox.rbxlx"
    info = pack_glb(args.glb, place)
    script_dir = Path(__file__).resolve().parent
    shutil.copyfile(
        script_dir / "preview_south_hall.luau", output / "preview_south_hall.luau"
    )
    launcher = output / "Open South Hall.command"
    shutil.copyfile(script_dir / "open_south_hall.command", launcher)
    launcher.chmod(0o755)
    print(
        len(info["meshes"]),
        "meshes,",
        sum(m["faces"] for m in info["meshes"]),
        "triangles,",
        len(info["images"]),
        "distinct images",
    )
    print(launcher)


if __name__ == "__main__":
    main()
