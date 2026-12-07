"""Place the final South Hall GLB in the pinned walking-scale Berkeley assembly.

From the project root, run this script with `build/berkeley-walking-scale
build/south-hall-final --validator-module /path/to/node_modules/gltf-validator`.
The new GLB and its verification receipt are written next to the standalone model.
"""

import argparse
import copy
import hashlib
import json
import struct
import subprocess
from pathlib import Path

import numpy as np

CAMPUS = "c3bb23c2c414ba7d5bd659ca8a8cb43609e566605be62f1f4633088bfd9fd7b5"
LANDMARK = "24b243aff1d3c027f4ec7ccfc54822d403e4a3568120150bf2cfdc26020996ef"
SOURCE_FEATURE = "w24024509"
VALIDATE = """
const fs = require('node:fs');
const validator = require(process.argv[1]);
validator.validateBytes(new Uint8Array(fs.readFileSync(process.argv[2])), {maxIssues:0}).then(r => {
 const i = r.issues;
 console.log(JSON.stringify({errors:i.numErrors,warnings:i.numWarnings,infos:i.numInfos}));
 process.exitCode = i.numErrors || i.numWarnings ? 1 : 0;
}).catch(err => {console.error(err);process.exitCode=1});
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_glb(path, expected=None):
    data = path.read_bytes()
    if expected and sha(data) != expected:
        raise ValueError(f"Unexpected source version: {path}")
    magic, version, length, json_length, chunk = struct.unpack_from("<4sIII4s", data)
    assert (magic, version, length, chunk) == (b"glTF", 2, len(data), b"JSON")
    header = json.loads(data[20 : 20 + json_length])
    bin_length, chunk = struct.unpack_from("<I4s", data, 20 + json_length)
    binary = data[28 + json_length :]
    assert chunk == b"BIN\0" and len(binary) == bin_length
    assert len(header["buffers"]) == 1 and len(header["scenes"]) == 1
    assert header["scenes"][0]["nodes"] == list(range(len(header["nodes"])))
    return header, memoryview(binary)


def wire_glb(tree, binary):
    metadata = json.dumps(tree, separators=(",", ":"), ensure_ascii=False).encode()
    metadata += b" " * (-len(metadata) % 4)
    binary.extend(b"\0" * (-len(binary) % 4))
    total = 28 + len(metadata) + len(binary)
    return (
        struct.pack("<4sIII4s", b"glTF", 2, total, len(metadata), b"JSON")
        + metadata
        + struct.pack("<I4s", len(binary), b"BIN\0")
        + binary
    )


def dependencies(kind, data, resolve):
    """Rewrite only references in the glTF structures used by the two pinned files."""
    item = copy.deepcopy(data)
    if kind == "meshes":
        for p in item["primitives"]:
            p["indices"] = resolve("accessors", p["indices"])
            p["attributes"] = {
                k: resolve("accessors", v) for k, v in p["attributes"].items()
            }
            if "material" in p:
                p["material"] = resolve("materials", p["material"])
    elif kind in ("accessors", "images"):
        item["bufferView"] = resolve("bufferViews", item["bufferView"])
    elif kind == "textures":
        item["source"] = resolve("images", item["source"])
    elif kind == "materials":
        # Includes the albedo map and the final model's normal maps.
        for scope in (item, item["pbrMetallicRoughness"]):
            for key, value in scope.items():
                if key.endswith("Texture"):
                    value["index"] = resolve("textures", value["index"])
    return item


def view_bytes(view, binary):
    assert view["buffer"] == 0
    start = view.get("byteOffset", 0)
    return binary[start : start + view["byteLength"]]


def copy_scene(source, destination, out_buffer, include, translation):
    tree, binary = source
    mapping = {}

    def copy_resource(kind, index):
        key = kind, index
        if key in mapping:
            return mapping[key]
        src = tree[kind][index]
        if kind == "bufferViews":
            out_buffer.extend(b"\0" * (-len(out_buffer) % 4))
            item = {**src, "byteOffset": len(out_buffer)}
            out_buffer.extend(view_bytes(src, binary))
        else:
            item = dependencies(kind, src, copy_resource)
        objects = destination.setdefault(kind, [])
        mapping[key] = len(objects)
        objects.append(item)
        return mapping[key]

    for node in tree["nodes"]:
        if not include(node):
            continue
        assert set(node) <= {"mesh", "matrix", "name", "translation"}
        item = {**node, "mesh": copy_resource("meshes", node["mesh"])}
        if translation is not None:
            assert "matrix" not in item and "translation" not in item
            item["translation"] = translation.tolist()
        destination["nodes"].append(item)


def scene_signatures(source):
    """Resolve each mesh to the bytes and material metadata actually visible to its nodes."""
    tree, binary = source
    hashes = {}

    def fingerprint(kind, index):
        key = kind, index
        if key in hashes:
            return hashes[key]
        src = tree[kind][index]
        if kind == "bufferViews":
            item = {k: v for k, v in src.items() if k not in ("byteOffset", "buffer")}
            item["content_sha256"] = sha(view_bytes(src, binary))
        else:
            item = dependencies(kind, src, fingerprint)
        hashes[key] = sha(
            json.dumps(item, sort_keys=True, separators=(",", ":")).encode()
        )
        return hashes[key]

    records = {}
    for n in tree["nodes"]:
        assert n["name"] not in records
        matrix = np.diag([1.0, 1.0, 1.0, 1.0])
        if "matrix" in n:
            matrix = np.array(n["matrix"]).reshape((4, 4), order="F")
        if "translation" in n:
            assert "matrix" not in n
            matrix[:3, 3] = n["translation"]
        records[n["name"]] = (fingerprint("meshes", n["mesh"]), matrix)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campus", type=Path)
    parser.add_argument("landmark", type=Path)
    parser.add_argument("--validator-module", type=Path, required=True)
    parser.add_argument(
        "--campus-sha256",
        default=CAMPUS,
        help="Expected SHA-256 of the input campus GLB",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Path for a separate combined GLB and its JSON receipt",
    )
    args = parser.parse_args()
    if args.campus_sha256 != CAMPUS and args.output is None:
        parser.error("Specify a separate --output for a different campus assembly")
    output = args.output or args.landmark / "campus-with-south-hall.glb"
    campus_meta = json.loads((args.campus / "manifest.json").read_text())
    landmark_meta = json.loads((args.landmark / "manifest.json").read_text())
    assert (
        campus_meta["assembly_sha256"] == args.campus_sha256
        and landmark_meta["assembly_sha256"] == LANDMARK
    )
    if any(
        campus_meta[k] != landmark_meta[k]
        for k in ("bounds_wsen", "axes", "meters_per_stud")
    ):
        raise ValueError("Landmark and campus geographic frames differ")
    inputs = [
        (args.campus / campus_meta["assembly"]).resolve(),
        (args.landmark / landmark_meta["assembly"]).resolve(),
    ]
    if output.suffix != ".glb" or output.resolve() in inputs:
        parser.error("Provide a distinct .glb destination")
    south = next(f for f in campus_meta["features"] if f["id"] == SOURCE_FEATURE)
    mark = f"{south['owner']}_{south['id']}_"
    campus = read_glb(args.campus / campus_meta["assembly"], args.campus_sha256)
    landmark = read_glb(args.landmark / landmark_meta["assembly"], LANDMARK)
    shift = (
        np.array(landmark_meta["origin_east_up_south_m"])
        - campus_meta["assembled_origin_east_up_south_m"]
    )
    tree = {
        "asset": campus[0]["asset"],
        "scene": 0,
        "scenes": [{"nodes": []}],
        "nodes": [],
    }
    binary = bytearray()
    copy_scene(campus, tree, binary, lambda n: not n["name"].startswith(mark), None)
    copy_scene(landmark, tree, binary, lambda n: True, shift)
    tree["buffers"] = [{"byteLength": len(binary)}]
    tree["scenes"][0]["nodes"] = list(range(len(tree["nodes"])))

    temp = output.with_suffix(".partial")
    temp.write_bytes(wire_glb(tree, binary))
    baseline, inserted, actual = (
        scene_signatures(s) for s in (campus, landmark, read_glb(temp))
    )
    removed = sorted(n for n in baseline if n.startswith(mark))
    retained = set(baseline) - set(removed)
    assert len(removed) == 22 and len(inserted) == 58
    assert retained.isdisjoint(inserted) and set(actual) == (retained | set(inserted))
    for name in retained:
        assert actual[name][0] == baseline[name][0]
        np.testing.assert_array_equal(actual[name][1], baseline[name][1])
    for name in inserted:
        assert actual[name][0] == inserted[name][0]
        matrix = inserted[name][1].copy()
        matrix[:3, 3] += shift
        np.testing.assert_array_equal(actual[name][1], matrix)

    validated = subprocess.run(
        ["node", "-e", VALIDATE, str(args.validator_module.resolve()), str(temp)],
        check=True,
        capture_output=True,
        text=True,
    )
    receipt = {
        "campus_source_sha256": args.campus_sha256,
        "landmark_source_sha256": LANDMARK,
        "output_sha256": sha(temp.read_bytes()),
        "feature_id": SOURCE_FEATURE,
        "source_node_count": len(baseline),
        "removed_old_nodes": removed,
        "preserved_nodes": len(retained),
        "inserted_nodes": sorted(inserted),
        "output_node_count": len(actual),
        "translated_east_up_south_m": shift.tolist(),
        "verification": "Reopened GLB. Matched every retained and inserted mesh's primitive definitions, topology, vertex attributes, materials and encoded image bytes by recursive content fingerprints. Every retained world transform is numerically identical. Each inserted world transform equals its original plus the origin difference.",
        "khronos_gltf_validator": json.loads(validated.stdout),
    }
    temp.replace(output)
    output.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: receipt[k]
                for k in (
                    "output_sha256",
                    "preserved_nodes",
                    "output_node_count",
                    "translated_east_up_south_m",
                    "khronos_gltf_validator",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
