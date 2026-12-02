"""Read a packed Studio place and compare each stored triangle corner to the source GLB."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh


def children(item):
    return {child.findtext("Properties/string[@name='Name']"): child
            for child in item.findall("Item")}


def blob(item):
    chunks = children(item)
    return base64.b64decode("".join(chunks[k].findtext("Properties/string[@name='Value']")
                                    for k in sorted(chunks)), validate=True)


def verify(source, place):
    with source.open("rb") as file:
        decoded = trimesh.exchange.gltf.load_glb(file, process=False)
    scene = trimesh.load_scene(decoded, process=False)
    storage = children(ET.parse(place).getroot())["ServerStorage"]
    payload = children(children(storage)["SouthHallPreviewData"])
    meta = json.loads(payload["manifest"].findtext("Properties/string[@name='Value']"))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == meta["sha256"]
    assert sorted(x["name"] for x in meta["meshes"]) == sorted(scene.graph.nodes_geometry)
    geometry = children(payload["Geometry"])
    max_error = 0.
    for info in meta["meshes"]:
        transform, key = scene.graph[info["name"]]
        mesh = scene.geometry[key].copy()
        mesh.apply_transform(transform)
        raw = blob(geometry[info["key"]])
        offset = 0
        tables = []
        for count, (width, dtype) in zip(info["counts"], [(3,"<f4"), (3,"<f4"), (2,"<f4"), (4,"u1")]):
            table = np.frombuffer(raw, dtype, count * width, offset).reshape(count, width)
            tables.append(table)
            offset += table.nbytes
        corners = np.frombuffer(raw, "<u2", offset=offset).reshape(len(mesh.faces), 3, len(tables))
        xyz = (tables[0][corners[:,:,0]] + info["center"]) * .28
        error = float(np.abs(xyz - mesh.vertices[mesh.faces]).max())
        assert error < .0001
        max_error = max(error, max_error)
        authored = decoded["geometry"][key].get("vertex_normals")
        if authored is None:
            expected = np.array(mesh.face_normals)
            expected[np.linalg.norm(expected, axis=1) < 1e-12] = (0, 1, 0)
            expected = np.repeat(expected[:,None,:], 3, axis=1)
        else:
            expected = trimesh.util.unitize(np.asarray(authored) @ np.linalg.inv(transform[:3,:3]))[mesh.faces]
        np.testing.assert_allclose(tables[1][corners[:,:,1]], expected, atol=1e-6)
        if mesh.visual.kind == "vertex":
            np.testing.assert_array_equal(tables[3][corners[:,:,3]], mesh.visual.vertex_colors[mesh.faces])
        else:
            uv = mesh.visual.uv.copy()
            uv[:,1] = 1 - uv[:,1]
            np.testing.assert_allclose(tables[2][corners[:,:,2]], uv[mesh.faces], rtol=0, atol=.0001)
    images = children(payload["Images"])
    for digest, dims in meta["images"].items():
        pixels = blob(images[digest])
        assert len(pixels) == dims[0] * dims[1] * 4
        assert hashlib.sha256(str(tuple(dims)).encode() + pixels).hexdigest() == digest
    return dict(meshes=len(geometry), faces=sum(x["faces"] for x in meta["meshes"]),
                images=len(images), max_coordinate_error_m=max_error, source=meta["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("place",type=Path)
    print(json.dumps(verify(**vars(parser.parse_args())),indent=2))
