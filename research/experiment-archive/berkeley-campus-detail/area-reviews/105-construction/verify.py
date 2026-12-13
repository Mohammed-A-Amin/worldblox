"""Build a local copy and compare all existing native mesh data and facade rows."""
import base64
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import children_by_name, geometry_columns
from native_etcheverry_south import PLACE_VALUE, replay_etcheverry_south

directory = Path(__file__).resolve().parent
base = directory.parents[1] / "ground-photo-campus-v11-verified"
source = next(base.rglob("*.rbxlx"))
candidate = directory / "local-verification" / source.name
candidate.parent.mkdir(exist_ok=True)
shutil.copyfile(source, candidate)
shutil.copyfile(source.with_name("conversion.json"), candidate.with_name("conversion.json"))
receipt = replay_etcheverry_south(candidate, base / "Rebuilt" / "geometry")

def unpack(path):
    root = children_by_name(ET.parse(path).getroot())
    package = children_by_name(children_by_name(root["ReplicatedStorage"])["WorldbloxPreview"])
    manifest = json.loads(package["manifest"].findtext(PLACE_VALUE))
    rows = [row for batch in children_by_name(package["FacadeBatches"]).values()
            for row in json.loads(batch.findtext(PLACE_VALUE))]
    return package, manifest, rows

before, old, old_rows = unpack(source)
after, new, new_rows = unpack(candidate)
assert new_rows == [row for row in old_rows if row["id"] not in receipt["removed_procedural_children"]]
assert new["meshes"][:len(old["meshes"])] == old["meshes"]
assert {k:v for k,v in new.items() if k not in {"meshes", "triangles"}} == {
    k:v for k,v in old.items() if k not in {"meshes", "triangles"}
}
assert new["triangles"] == old["triangles"] + sum(receipt["mesh_triangles"].values())
old_arrays, new_arrays = (children_by_name(package["Geometry"]) for package in (before, after))
for key, item in old_arrays.items():
    assert ET.tostring(item) == ET.tostring(new_arrays[key]), key
for box in ("Build", "AfterBuild", "Images", "LocalFacadePlacements"):
    assert ET.tostring(before[box]) == ET.tostring(after[box]), box
for row in new["meshes"][len(old["meshes"]):]:
    folder = children_by_name(new_arrays[row["key"]])
    blob = base64.b64decode("".join(item.findtext(PLACE_VALUE) for _,item in sorted(folder.items())), validate=True)
    xyz, normals, uv, color = geometry_columns(row, blob)
    cross = np.cross(xyz[:,1]-xyz[:,0], xyz[:,2]-xyz[:,0])
    assert np.all(np.einsum("ij,ij->i",cross,normals[:,0]) > 0)
    assert np.isfinite(xyz).all() and np.all(color[...,3] == 255)
    assert row["walkable"] is False and not row.get("collisionProxy")
assert json.loads(candidate.with_name("conversion.json").read_text()) == {"place": candidate.name, **new}
receipt["verification"] = {
    "command": "python -B verify.py with repository and accuracy-pilot on PYTHONPATH",
    "existing_native_arrays_byte_identical": len(old_arrays),
    "only_authorized_facade_rows_removed": True,
    "decoded_new_mesh_winding_finite_and_noncolliding": True,
    "runtime_and_image_payloads_unchanged": True,
    "conversion_sidecar_matches": True,
    "studio_runtime": "unrun",
}
(directory / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2), flush=True)
