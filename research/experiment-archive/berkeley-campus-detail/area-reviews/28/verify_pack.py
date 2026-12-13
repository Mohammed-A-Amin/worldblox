"""Pack the two GLB roof nodes alone and measure native round-trip geometry."""
import json

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from probe import OUT, native_blobs
from worldblox.studio_preview import pack

GLB = OUT / "library-roof-replacements.glb"
destination = OUT / "packing-check"
destination.mkdir(exist_ok=True)
place = destination / "Library Roof Geometry Check.rbxlx"
meta = pack(GLB, place)
assert len({row["maps"]["ColorMap"] for row in meta["meshes"]}) == 2
entries = meta["meshes"]
found = native_blobs({row["key"] for row in entries}, place)
scene = trimesh.load(GLB, force="scene", process=False)
details = {}
for node, mesh in scene.geometry.items():
    chunks = [row for row in entries if row["node"] == node]
    assert chunks
    decoded = []
    for row in chunks:
        blob = found[row["key"]]
        n = row["counts"][0]
        xyz = np.frombuffer(blob, "<f4", n * 3).reshape(-1, 3).astype(float)
        xyz = (xyz + row["center"]) * meta["metersPerStud"]
        byte_offset = sum(count * size for count, size in zip(row["counts"], (12, 12, 8, 4)))
        faces = np.frombuffer(blob, "<u2", offset=byte_offset).reshape(-1, 3, len(row["counts"]))[:, :, 0]
        decoded.extend(xyz[faces])
    native = np.asarray(decoded)
    glb = mesh.triangles
    assert native.shape == glb.shape
    _, match = cKDTree(native.mean(axis=1)).query(glb.mean(axis=1))
    assert len(np.unique(match)) == len(match)
    error = np.max(np.linalg.norm(native[match] - glb, axis=2))
    assert error < 0.001
    details[node] = {"faces": len(native), "chunks": len(chunks), "max_position_delta_m": float(error)}

(destination / "round-trip.json").write_text(json.dumps(details, indent=2) + "\n")
print(json.dumps(details, indent=2))
