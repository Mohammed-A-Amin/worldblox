"""Hard architectural edges and repeatable metric paving materials on a campus GLB."""

import argparse
import re
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
from generate import read_glb, sha, wire_glb, write_json
from PIL import Image


def pavement(kind):
    """A 2.4 m repeat. Block layouts and joints are visual priors."""
    y, x = np.indices((512, 512))
    rng = np.random.default_rng(2941)
    palette = {
        "concrete": [164, 160, 150],
        "pavers": [161, 147, 130],
        "brick": [151, 99, 77],
        "asphalt": [87, 87, 86],
    }
    base = np.asarray(palette[kind])
    noise = rng.normal(0, 3.5, (512, 512))
    if kind != "asphalt":
        cols, rows = (2, 2) if kind == "concrete" else (8, 16)
        row = y * rows // 512
        shifted = x + (row % 2) * (256 // cols) if kind != "concrete" else x
        col = (shifted * cols // 512) % cols
        noise += rng.uniform(-6, 6, (rows, cols))[row, col]
        joint = (shifted % (512 // cols) < 2) | (y % (512 // rows) < 2)
        noise[joint] -= 24
    im = Image.fromarray(np.clip(base + noise[:, :, None], 0, 255).astype("uint8"))
    stream = BytesIO()
    im.save(stream, format="PNG")
    return stream.getvalue()


def finish(source, target):
    if target.exists():
        raise ValueError("Choose a fresh output directory")
    tree, raw = read_glb(source / "campus.glb")
    blob = bytearray(raw)

    def append(data, **fields):
        blob.extend(b"\0" * (-len(blob) % 4))
        view = dict(buffer=0, byteOffset=len(blob), byteLength=len(data), **fields)
        tree["bufferViews"].append(view)
        blob.extend(data)
        return len(tree["bufferViews"]) - 1

    def material(name):
        pbr = {"metallicFactor": 0, "roughnessFactor": 0.92}
        if name != "matte":
            texture = append(pavement(name))
            tree["images"].append({"bufferView": texture, "mimeType": "image/png"})
            tree["textures"].append({"source": len(tree["images"]) - 1})
            pbr["baseColorTexture"] = {"index": len(tree["textures"]) - 1}
        tree["materials"].append(
            {"name": "procedural_" + name, "pbrMetallicRoughness": pbr}
        )
        return len(tree["materials"]) - 1

    materials = {}
    counts = Counter()
    for node in tree["nodes"]:
        name = node["name"]
        match = re.fullmatch(r"r\d+_c\d+_(concrete|brick|pavers|asphalt)_\d+", name)
        urban = (
            match
            or name.startswith(("bays_", "rail_"))
            or name.endswith(("_building", "_mapped_doors"))
            or re.fullmatch(r"r\d+_c\d+_wall_\d+", name)
        )
        if not urban:
            continue
        mat = match[1] if match else "matte"
        for p in tree["meshes"][node["mesh"]]["primitives"]:
            attr = p["attributes"]
            # glTF specifies flat face normals when NORMAL is absent.
            attr.pop("NORMAL", None)
            if not match and "material" in p:
                counts["hard_edges_existing_material"] += 1
                continue
            if mat not in materials:
                materials[mat] = material(mat)
            p["material"] = materials[mat]
            counts[mat] += 1
            if not match:
                continue
            a = tree["accessors"][attr["POSITION"]]
            v = tree["bufferViews"][a["bufferView"]]
            assert (
                a["type"] == "VEC3"
                and a["componentType"] == 5126
                and v.get("byteStride", 12) == 12
            )
            pos = np.frombuffer(
                raw,
                dtype="<f4",
                count=a["count"] * 3,
                offset=v.get("byteOffset", 0) + a.get("byteOffset", 0),
            ).reshape(-1, 3)
            matrix = np.array(node.get("matrix", np.eye(4).ravel())).reshape(4, 4).T
            world = (
                pos @ matrix[:3, :3].T
                + matrix[:3, 3]
                + np.array(node.get("translation", [0, 0, 0]))
            )
            uv = np.asarray(world[:, [0, 2]] / 2.4, dtype="<f4")
            view = append(uv.tobytes(), target=34962)
            tree["accessors"].append(
                {
                    "bufferView": view,
                    "componentType": 5126,
                    "count": len(uv),
                    "type": "VEC2",
                }
            )
            attr["TEXCOORD_0"] = len(tree["accessors"]) - 1
            attr.pop("COLOR_0", None)
    tree["buffers"][0]["byteLength"] = len(blob)
    target.mkdir(parents=True)
    (target / "campus.glb").write_bytes(wire_glb(tree, blob))
    write_json(
        target / "surfaces.json",
        {
            "source": sha((source / "campus.glb").read_bytes()),
            "counts": counts,
            "repeat_m": 2.4,
        },
    )
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    a = parser.parse_args()
    finish(a.source, a.target)
