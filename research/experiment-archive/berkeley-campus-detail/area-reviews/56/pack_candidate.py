"""Apply the reviewed face delta to an offline copy of the exact v2 native package."""
from hashlib import sha256
import json
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, geometry_columns, load_place, once
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners, TRIANGLE_LIMIT, EXTENT_LIMIT

import prototype as p


def value(item):
    return item.find('Properties/string[@name="Value"]')


def pack():
    source = once(p.V2)
    destination = p.OUT / "Bancroft East Eave Candidate.rbxlx"
    root = ET.parse(source)
    storage = children_by_name(root.getroot())["ReplicatedStorage"]
    preview = children_by_name(storage)["WorldbloxPreview"]
    components = children_by_name(preview)
    manifest = json.loads(value(components["manifest"]).text)
    geometry = components["Geometry"]
    geometry_keys = children_by_name(geometry)
    delta = p.read(p.OUT / "native-face-delta.json")
    payload = np.load(p.OUT / "native-face-delta.npz")
    glb = trimesh.load_scene(p.OUT / "bancroft-native-nodes.glb", process=False)
    source_meta, original_recipe, source_blobs, original_images, original_runtime = load_place(source)
    mesh_rows = {m["key"]: m for m in manifest["meshes"]}
    kits = {m["node"]: m for m in manifest["meshes"] if m["node"].startswith("Kit-")}
    materials = {"east_eave_granite": mesh_rows[p.GRANITE],
                 "east_eave_clay_tile": mesh_rows[p.CLAY],
                 "east_eave_south_cornice_tail": kits["Kit-SillBand"]}
    scale = manifest["metersPerStud"]
    edited = set(delta["nodes"])
    added = {}
    expected = {}
    for k, m in glb.geometry.items():
        pos = payload[k + "_positions_m"] / scale
        uv = payload[k + "_native_uv"]
        normals = trimesh.unitize(np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]))
        normals = np.repeat(normals[:, None, :], 3, axis=1)
        if k in edited:
            entry = mesh_rows[k]
            assert sha256(source_blobs[k]).hexdigest() == delta["nodes"][k]["source_payload_sha256"]
            old_p, old_n, old_uv = geometry_columns(entry, source_blobs[k])
            drop = delta["nodes"][k]["remove_faces_zero_based"]
            # Keep the existing centre so untouched packed position rows stay bit exact.
            center = np.asarray(entry["center"])
            pos = np.concatenate((np.delete(old_p, drop, axis=0), pos - center))
            normals = np.concatenate((np.delete(old_n, drop, axis=0), normals))
            uv = np.concatenate((np.delete(old_uv, drop, axis=0), uv))
            geometry.remove(geometry_keys[k])
        else:
            k_new = f"mesh_{len(manifest['meshes']):05}"
            entry = dict(materials[k], node=f"r02_c04_w24024508_0_{k}", key=k_new, chunk=1, walkable=False)
            added[k_new] = k
            assert k_new not in mesh_rows
            manifest["meshes"].append(entry)
            points = pos.reshape(-1, 3)
            center = (points.min(0) + points.max(0)) / 2
            entry["center"] = center.tolist()
            pos -= center
        assert len(pos) <= TRIANGLE_LIMIT and np.ptp(pos.reshape(-1, 3), axis=0).max() <= EXTENT_LIMIT
        packed, counts = pack_corners([(pos, "<f4"), (normals, "<f4"), (uv, "<f4")])
        entry.update(counts=counts, faces=len(pos))
        put_bytes(geometry, entry["key"], packed)
        expected[entry["key"]] = [column.astype("<f4") for column in (pos, normals, uv)]
        m_expected = (pos + center) * scale
        np.testing.assert_allclose(m.triangles, m_expected, atol=8e-6, rtol=0)

    manifest["triangles"] = sum(row["faces"] for row in manifest["meshes"])
    value(components["manifest"]).text = json.dumps(manifest, separators=(",", ":"))
    removed = set(delta["remove_module_instances"])
    seen = set()
    for batch in children_by_name(components["FacadeBatches"]).values():
        slot = value(batch)
        rows = json.loads(slot.text)
        keep = [row for row in rows if row["id"] not in removed]
        if len(keep) != len(rows):
            seen.update(row["id"] for row in rows if row["id"] in removed)
            slot.text = json.dumps(keep, separators=(",", ":"))
    assert seen == removed

    root.write(destination, encoding="utf-8", xml_declaration=True)
    restored, recipe, blobs, images, runtime = load_place(destination)
    assert original_images == images
    assert original_runtime == runtime
    for attr in ("views", "kits"):
        assert original_recipe[attr] == recipe[attr]
    assert [r for r in original_recipe["modules"] if r["id"] not in removed] == recipe["modules"]
    assert {k for k in source_blobs if blobs[k] != source_blobs[k]} == edited
    assert set(blobs) - set(source_blobs) == set(added)
    for row in restored["meshes"]:
        k = row["key"]
        if k in expected:
            for actual, target in zip(geometry_columns(row, blobs[k]), expected[k], strict=True):
                np.testing.assert_array_equal(actual, target)
        else:
            assert row == mesh_rows[k]
    receipt = {"place": destination.name, "edited_nodes": sorted(edited), "added_nodes": added,
               "unchanged_geometry_blobs": len(source_blobs) - len(edited),
               "unchanged_image_blobs": len(images), "unchanged_placement_instances": len(recipe["modules"]),
               "runtime_and_spawn_byte_equal": True}
    (p.OUT / "native-readback.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    pack()
