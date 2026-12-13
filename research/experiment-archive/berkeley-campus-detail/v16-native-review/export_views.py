"""Build a small independently rendered excerpt from the current packed place."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh
from trimesh.visual.material import PBRMaterial

from benchmark_native import geometry_columns, load_place, once
from build_pilot import BENCH
from worldblox.export import write_json


def export(site, output):
    metadata, recipe, blobs, images, _ = load_place(once(site))
    scale = metadata["metersPerStud"]
    surfaces = {key: Image.frombytes("RGBA", tuple(size), images[key])
                for key, size in metadata["images"].items()}
    materials = {}

    def mesh_for(row):
        points, normals, uv, *colors = geometry_columns(row, blobs[row["key"]])
        vertices = (points.astype(float).reshape(-1, 3) + row["center"]) * scale
        faces = np.arange(len(vertices)).reshape(-1, 3)
        properties = {}
        maps = row["maps"]
        if maps:
            identity = tuple(sorted(maps.items())), row["doubleSided"]
            if identity not in materials:
                texture = {name: surfaces[maps[key]] for key, name in
                           (("ColorMap", "baseColorTexture"), ("NormalMap", "normalTexture"))
                           if key in maps}
                rough = surfaces[maps["RoughnessMap"]].getchannel(0) if "RoughnessMap" in maps else None
                metal = surfaces[maps["MetalnessMap"]].getchannel(0) if "MetalnessMap" in maps else None
                if rough is not None or metal is not None:
                    size = (rough if rough is not None else metal).size
                    rough = rough.resize(size) if rough is not None else Image.new("L", size, 255)
                    metal = metal.resize(size) if metal is not None else Image.new("L", size, 0)
                    texture["metallicRoughnessTexture"] = Image.merge("RGB", (Image.new("L", size, 255), rough, metal))
                materials[identity] = PBRMaterial(doubleSided=row["doubleSided"],
                                                  roughnessFactor=1.0, metallicFactor=1.0, **texture)
            uvs = uv.reshape(-1, 2).copy()
            uvs[:, 1] = 1 - uvs[:, 1]
            properties["visual"] = trimesh.visual.TextureVisuals(uv=uvs, material=materials[identity])
        if colors:
            properties["vertex_colors"] = colors[0].reshape(-1, 4).copy()
        return trimesh.Trimesh(vertices, faces, vertex_normals=normals.reshape(-1, 3),
                               process=False, **properties)

    requests = [
        ("Upper Sproul", "Ludwig-Fountain-seat-wall", [8, 2.4, 11], [0, .55, 0], 48),
        ("Pimentel Hall", "w24024504_0_0_0_building-west-entry-and-coping", [-30, 3.5, 6], [0, -2.3, 0], 40),
        ("Senior Hall", "w25887540_0_0_0_building-wall-finish", [-20, -1.8, 10], [0, 0, 0], 42),
    ]
    templates = {row["node"]: mesh_for(row) for row in metadata["meshes"]
                 if row["node"].startswith("Kit-")}
    shots = {}
    for title, subject, eye_offset, look_offset, fov in requests:
        anchor = next(row for row in metadata["meshes"] if row["node"].endswith(subject))
        center = np.array(anchor["center"]) * scale
        eye = center + eye_offset
        look = center + look_offset
        scene = trimesh.Scene()
        radius = 80
        for row in metadata["meshes"]:
            if row.get("collisionProxy") or row["node"] in templates:
                continue
            pos = np.array(row["center"]) * scale
            if np.linalg.norm(pos[[0, 2]] - center[[0, 2]]) <= radius + 60:
                mesh = mesh_for(row)
                bounds = mesh.bounds[:, [0, 2]]
                distance = np.maximum(bounds[0] - center[[0, 2]], center[[0, 2]] - bounds[1])
                if np.linalg.norm(np.maximum(distance, 0)) <= radius:
                    scene.add_geometry(mesh, node_name=row["key"], geom_name=row["key"])
        for item in recipe["modules"]:
            if np.linalg.norm(np.asarray(item["xyz"])[[0, 2]] - center[[0, 2]]) > radius:
                continue
            key = "Kit-" + item["kit"]
            scene.geometry[key] = templates[key]
            scene.graph.update(frame_to=item["id"], matrix=BENCH["instance_transform"](item), geometry=key)
        scene.export(output/(title + ".glb"))
        shots[title] = dict(eye=(eye/scale).tolist(), target=(look/scale).tolist(), fov=fov)
        print(title, len(scene.geometry), flush=True)
    write_json(output/"poses.json", shots)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("site", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.site, args.output)
