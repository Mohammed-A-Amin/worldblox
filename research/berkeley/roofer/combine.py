"""Compose verified native and locally fitted geometry without touching source materials."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.berkeley.roofer.assemble import glb
from worldblox.export import write_json


def signature(file):
    tree, data = glb.GLB_TOOLS["read_glb"](file)
    return tree, data, glb.GLB_TOOLS["scene_signatures"]((tree, data))


def copy_attribute(source, data, index, target, binary):
    attr = source["accessors"][index]
    view = source["bufferViews"][attr["bufferView"]]
    binary.extend(b"\x00" * (-len(binary) % 4))
    target["bufferViews"].append({**view, "byteOffset": len(binary)})
    binary.extend(glb.GLB_TOOLS["view_bytes"](view, data))
    target["accessors"].append({**attr, "bufferView": len(target["bufferViews"]) - 1})
    return len(target["accessors"]) - 1


def combine(args):
    receipt = json.loads((args.native / "assembly.json").read_bytes())
    audit = json.loads(args.fusion_verification.read_bytes())
    for file, digest in (
        (args.native / "campus.glb", receipt["assembly_sha256"]),
        (args.original, audit["original_assembly_sha256"]),
        (args.fusion, audit["assembly_sha256"]),
    ):
        if glb.file_hash(file) != digest:
            raise ValueError(f"Source changed: {file}")
    args.output.mkdir(parents=True, exist_ok=False)
    parent, base_data, sign = signature(args.native / "campus.glb")
    _, _, before = signature(args.original)
    fusion, fusion_data, fitted = signature(args.fusion)
    binary = bytearray(base_data)
    indices = {n["name"]: n["mesh"] for n in fusion["nodes"]}
    touched = set()
    for n in parent["nodes"]:
        name = n["name"]
        if (
            not name.endswith("_building")
            or name in receipt["replaced_nodes"]
            or before[name][0] == fitted[name][0]
        ):
            continue
        if sign[name][0] != before[name][0] or not np.array_equal(
            sign[name][1], before[name][1]
        ):
            raise ValueError(f"Input shell changed for {name}")
        old = parent["meshes"][n["mesh"]]["primitives"][0]
        new = fusion["meshes"][indices[name]]["primitives"][0]
        for key in ("POSITION", "NORMAL"):
            old["attributes"][key] = copy_attribute(
                fusion, fusion_data, new["attributes"][key], parent, binary
            )
        touched.add(name)
    parent["buffers"][0]["byteLength"] = len(binary)
    target = args.output / "campus.glb"
    target.write_bytes(glb.GLB_TOOLS["wire_glb"](parent, binary))
    after, _, check = signature(target)
    if set(sign) != set(check):
        raise ValueError("Output scene node inventory changed")
    for name, (digest, transform) in check.items():
        np.testing.assert_array_equal(sign[name][1], transform)
        if digest != (fitted if name in touched else sign)[name][0]:
            raise ValueError(f"Unexpected attribute, material or pose at {name}")
    if len(touched) == 0:
        raise ValueError("No compatible roofs")
    output = {
        "parent_sha256": receipt["assembly_sha256"],
        "assembly_sha256": glb.file_hash(target),
        "fusion_sha256": audit["assembly_sha256"],
        "foundation_checked_native_nodes": len(receipt["replaced_nodes"]),
        "unchanged_from_parent_nodes": len(check) - len(touched),
        "updated_matching_shell_nodes": sorted(touched),
        "preserved_images": len(after["images"]),
        "preserved_materials": len(after["materials"]),
    }
    write_json(args.output / "assembly.json", output)
    write_json(
        args.output / "scope.json",
        {"modified": sorted(touched), "added": [], "moved": [], "removed": []},
    )
    print(len(touched), output["assembly_sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("native", "original", "fusion", "fusion-verification", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    combine(p.parse_args())
