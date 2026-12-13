import base64
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, "research/berkeley/accuracy-pilot")
from audit_native_walls import read_manifest, streamed_values
from benchmark_native import geometry_columns, once

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[1] / "ground-photo-campus"
HOST = "r03_c05_w24025424_0_0_0_building"
NATIVE = once(BUILD)
ORIGIN = np.array(read_manifest(BUILD)["assembled_origin_east_up_south_m"])
MOUTH = np.array([833.8357683602896, 434.6749030645816])
AXIS = np.array([.95954, -.28106])
AXIS /= np.linalg.norm(AXIS)
IN = np.array([-AXIS[1], AXIS[0]])

def local(xyz):
    delta = xyz[..., [0, 2]] - (MOUTH - ORIGIN[[0,2]])
    return np.stack((delta @ AXIS, xyz[..., 1] + ORIGIN[1], delta @ IN), axis=-1)

def assembled(coords):
    x, h, d = np.asarray(coords).transpose()
    xy = MOUTH - ORIGIN[[0,2]] + x[:, None]*AXIS + d[:, None]*IN
    return np.column_stack((xy[:,0], h - ORIGIN[1], xy[:,1]))

def raw(triangles):
    vertices = triangles.reshape(-1, 3)
    mesh = trimesh.Trimesh(vertices, np.arange(len(vertices)).reshape(-1,3), process=False)
    mesh.merge_vertices(digits_vertex=5)
    return mesh

def decode(place, select):
    meta = json.loads(next(value for _, value in streamed_values(place, {"manifest"})))
    assert meta["metersPerStud"] == .28
    keys = {m["key"]:m for m in meta["meshes"] if select(m["node"])}
    packets = {key:[] for key in keys}
    for (_, key, chunk), value in streamed_values(place, {"Geometry"}, keys=keys):
        packets[key].append((chunk,value))
    triangles = {}
    for key, info in keys.items():
        blob = base64.b64decode("".join(value for _,value in sorted(packets[key])),validate=True)
        points = geometry_columns(info,blob)[0].astype(float)
        triangles.setdefault(info["node"], []).append((points + info["center"])*.28)
    return {name: np.concatenate(parts) for name, parts in triangles.items()}
