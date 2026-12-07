"""Compare the actual Roblox place payloads with a frozen reference build."""

import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from worldblox.export import write_json


def read(path):
    return json.loads(path.read_text())


def children_by_name(parent):
    return {item.findtext('Properties/string[@name="Name"]'): item for item in parent.findall("Item")}


def virtual_blobs(folder):
    return {name: base64.b64decode("".join(chunk.findtext('Properties/string[@name="Value"]')
                                         for _, chunk in sorted(children_by_name(blob).items())), validate=True)
            for name, blob in children_by_name(folder).items()}


def load_place(path):
    root = ET.parse(path).getroot()
    sections = children_by_name(root)
    package = children_by_name(children_by_name(sections["ReplicatedStorage"])["WorldbloxPreview"])
    manifest = json.loads(package["manifest"].findtext('Properties/string[@name="Value"]'))
    modules = json.loads(package["LocalFacadePlacements"].findtext('Properties/string[@name="Value"]'))
    modules["kits"].sort()  # Roblox indexes templates by name. Placement order stays exact.
    batches = package.get("FacadeBatches")
    if batches is not None:
        for _, batch in sorted(children_by_name(batches).items()):
            modules["modules"].extend(json.loads(batch.findtext('Properties/string[@name="Value"]')))
    identical_runtime = {
        "build": ET.tostring(package["Build"]),
        "placement": ET.tostring(package["AfterBuild"]),
        "spawn": ET.tostring(sections["Workspace"]),
        "player": ET.tostring(sections["StarterPlayer"]),
    }
    return manifest, modules, virtual_blobs(package["Geometry"]), virtual_blobs(package["Images"]), identical_runtime


def geometry_columns(info, blob):
    widths = (3, 3, 2, 4)
    tables = []
    offset = 0
    for i, count in enumerate(info["counts"]):
        dtype = np.dtype("<f4" if i < 3 else "u1")
        n = count * widths[i]
        tables.append(np.frombuffer(blob, dtype=dtype, count=n, offset=offset).reshape(count,widths[i]))
        offset += n*dtype.itemsize
    indices = np.frombuffer(blob, dtype="<u2", offset=offset).reshape(info["faces"],3,len(tables))
    return [table[indices[:,:,i]] for i,table in enumerate(tables)]


def once(folder):
    places = list(folder.glob("Roblox Studio/**/*.rbxlx"))
    if len(places) != 1:
        raise ValueError(f"Expected one Studio place in {folder}")
    return places[0]


def check(frozen, candidate):
    baseline = Path(frozen["root"])
    for name, expected in frozen["sha256"].items():
        with Path(name).open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest() != expected:
                raise ValueError(f"Frozen baseline changed: {name}")
    paths = [once(folder) for folder in (baseline,candidate)]
    (left, left_recipe, left_meshes, left_images, left_runtime), (
        right, right_recipe, right_meshes, right_images, right_runtime) = map(load_place, paths)
    mesh_pairs = list(zip(left["meshes"], right["meshes"]))  # Differences in count are a gate below.
    vertex_bounds_error = float(np.max(np.abs(np.asarray(left["bounds"])-right["bounds"])))
    attribute_deltas = {}
    different_nodes = Counter()
    mismatched_metadata = []
    checked_chunks = 0
    for a,b in mesh_pairs:
        if a != b:
            mismatched_metadata.append((a["node"], a["chunk"], sorted(k for k in a if a[k] != b.get(k))))
        indexed_match = ((a["node"],a["chunk"],a["faces"],len(a["counts"])) ==
                         (b["node"],b["chunk"],b["faces"],len(b["counts"])))
        if not indexed_match:
            continue
        checked_chunks += 1
        data_a, data_b = left_meshes[a["key"]], right_meshes[b["key"]]
        if data_a != data_b:
            different_nodes[a["node"]] += 1
            for name, m, n in zip(("positions","normals","uvs","colors"),
                                  geometry_columns(a,data_a),geometry_columns(b,data_b)):
                error = float(np.max(np.abs(m.astype(float)-n)))
                attribute_deltas[name] = max(attribute_deltas.get(name,0.),error)
    before = read(baseline/"Generation evidence.json")
    after = read(candidate/"Generation evidence.json")
    evaluated_fields = ("paving","facade_families","facade_modules","unsupported_facade_modules",
                        "mapped_doorways","recessed_facades","coordinated_roof_shapes","campus_refinement")
    changed_quality_metrics = [key for key in evaluated_fields if before[key] != after[key]]
    report = dict(baseline_place=str(paths[0]), native_place=str(paths[1]),
                  meshes=[len(left_meshes),len(right_meshes)], triangle_counts=[left["triangles"],right["triangles"]],
                  corresponding_chunks=checked_chunks, bounds_error_studs=vertex_bounds_error,
                  image_counts=[len(left_images),len(right_images)],
                  facade_modules=[len(left_recipe["modules"]),len(right_recipe["modules"])],
                  collision_chunks=sum(entry["walkable"] for entry in right["meshes"]),
                  collision_proxy_chunks=sum(entry.get("collisionProxy",False) for entry in right["meshes"]),
                  differing_geometry_blobs=sum(different_nodes.values()), max_attribute_deltas=attribute_deltas,
                  changed_quality_fields=changed_quality_metrics, different_nodes=different_nodes.most_common(20),
                  mismatched_metadata_examples=mismatched_metadata[:20],
                  gates=dict(all_meshes_exact=not mismatched_metadata and left_meshes==right_meshes,
                             all_textures_exact=left_images==right_images and left["images"]==right["images"],
                             opening_transforms_and_camera_exact=left_recipe==right_recipe,
                             runtime_and_spawn_exact=left_runtime==right_runtime,
                             bounds_within_0_05_studs=vertex_bounds_error<=.05,
                             same_source_inputs=before["source_manifest_sha256"]==after["source_manifest_sha256"],
                             same_quality_measurements=not changed_quality_metrics,
                             native_output_glb_free=not any(p.suffix.lower() in {".glb",".gltf"}
                                                           for p in candidate.rglob("*"))))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen",type=Path)
    parser.add_argument("city",choices=("berkeley","fremont"))
    parser.add_argument("candidate",type=Path)
    args = parser.parse_args()
    result = check(read(args.frozen)[args.city],args.candidate)
    write_json(args.frozen.parent/(args.city+"-parity.json"),result)
    print(json.dumps(result,indent=2))
    if not all(result["gates"].values()):
        parser.exit(1,"Native build differs from the frozen reference\n")
