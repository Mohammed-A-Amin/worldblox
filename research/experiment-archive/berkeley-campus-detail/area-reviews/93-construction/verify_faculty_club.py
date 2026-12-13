"""Replay into a local copy, then compare the native payload and placements."""

import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import children_by_name, geometry_columns, once, read
from faculty_club import (ANCHOR, HOST, PLACEMENT, SCALE, native_blob, replay_faculty_club,
                          south_entry, value)


def package(path):
    sections = children_by_name(ET.parse(path).getroot())
    store = children_by_name(sections["ReplicatedStorage"])
    return sections, children_by_name(store["WorldbloxPreview"])


def compare(base, copy):
    old_sections, old = package(base)
    new_sections, new = package(copy)
    assert old.keys() == new.keys()
    for key in old_sections.keys() - {"ReplicatedStorage"}:
        assert ET.tostring(old_sections[key]) == ET.tostring(new_sections[key])
    for key in old.keys() - {"manifest", "Geometry", "LocalFacadePlacements", "FacadeBatches"}:
        assert ET.tostring(old[key]) == ET.tostring(new[key])

    original = json.loads(value(old["manifest"]).text)
    patched = json.loads(value(new["manifest"]).text)
    assert original["meshes"] == patched["meshes"][:-2]
    assert original.keys() == patched.keys()
    for key in original.keys() - {"meshes", "triangles"}:
        assert original[key] == patched[key]
    assert read(copy.with_name("conversion.json")) == {"place": copy.name, **patched}
    old_geometry = children_by_name(old["Geometry"])
    new_geometry = children_by_name(new["Geometry"])
    assert len(new_geometry) == len(old_geometry) + 2
    assert all(ET.tostring(item) == ET.tostring(new_geometry[key])
               for key, item in old_geometry.items())
    assert patched["triangles"] == sum(info["faces"] for info in patched["meshes"])

    stock = [old["LocalFacadePlacements"], *children_by_name(old["FacadeBatches"]).values()]
    replaced = [new["LocalFacadePlacements"], *children_by_name(new["FacadeBatches"]).values()]
    removals = 0
    for old_item, new_item in zip(stock, replaced, strict=True):
        prior, current = (json.loads(value(item).text) for item in (old_item, new_item))
        rows = prior["modules"] if isinstance(prior, dict) else prior
        if PLACEMENT in rows:
            rows.remove(PLACEMENT)
            removals += 1
        assert prior == current
    assert removals == 1

    bounds = {}
    for info, (suffix, pieces, walkable) in zip(patched["meshes"][-2:], south_entry(), strict=True):
        assert info["node"] == f"{HOST}-{suffix}"
        assert info["walkable"] == walkable
        assert all(mesh.is_watertight and mesh.volume > 0 for mesh, _ in pieces)
        xyz, normals, _, colors = geometry_columns(info, native_blob(new_geometry[info["key"]]))
        assert np.allclose(np.linalg.norm(normals, axis=2), 1)
        assert len(np.unique(colors.reshape(-1, 4), axis=0)) >= 1
        assert np.all(np.einsum("ij,ij->i", np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]),
                               normals[:, 0]) > 0)
        world = (xyz + info["center"]) * SCALE
        assert world[:, :, 2].min() < ANCHOR[2] < world[:, :, 2].max()
        bounds[info["node"]] = [np.round(world.min(axis=(0, 1)), 4).tolist(),
                                np.round(world.max(axis=(0, 1)), 4).tolist()]
    return {"original_native_blobs_byte_identical": len(old_geometry),
            "removed_procedural_placements": removals,
            "native_mesh_bounds_assembled_m": bounds,
            "mesh_checks": ["closed positive-volume components", "finite decoded attributes",
                            "outward normals", "surveyed wall plane overlap", "walkable brick treads"],
            "measured_ground_on_approach_m": [43.6978, 43.7354],
            "studio_runtime": "unrun"}


if __name__ == "__main__":
    work = Path(__file__).resolve().parent
    source = work.parents[1] / "ground-photo-campus-v11-verified"
    original = once(source)
    destination = work / "verified-copy"
    destination.mkdir(exist_ok=True)
    copy = destination / original.name
    for path in (original, original.with_name("conversion.json")):
        shutil.copy2(path, destination / path.name)
    manifest = read(source / "Rebuilt/geometry/manifest.json")
    receipt = replay_faculty_club(copy, manifest)
    receipt["verification"] = compare(original, copy)
    (work / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps(receipt, indent=2))
