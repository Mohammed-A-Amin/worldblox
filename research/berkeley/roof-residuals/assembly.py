"""Apply roof-height changes to a copy of the emitted GLB without rewriting other assets."""

import json
import struct

import numpy as np
import trimesh


class RoofAssembly:
    def __init__(self, raw):
        if raw[:8] != b"glTF\x02\x00\x00\x00":
            raise ValueError("Expected a GLB v2 assembly")
        length, kind = struct.unpack_from("<I4s", raw, 12)
        if kind != b"JSON":
            raise ValueError("Missing JSON chunk")
        self.tree = json.loads(raw[20 : 20 + length])
        offset = 20 + length
        size, kind = struct.unpack_from("<I4s", raw, offset)
        if kind != b"BIN\x00" or size != len(raw) - offset - 8:
            raise ValueError("Expected one embedded binary chunk")
        self.binary = bytearray(raw[offset + 8 :])
        self.nodes = {
            node["name"]: node for node in self.tree["nodes"] if "mesh" in node
        }

    def _append_vec3(self, primitive, key, values):
        # Accessors or even bufferViews may be shared. Append private vectors and leave
        # every original stream intact, including other nodes' tangents and textures.
        raw = np.ascontiguousarray(values, dtype="<f4")
        dest = len(self.binary)
        self.binary.extend(raw.tobytes())
        views = self.tree["bufferViews"]
        views.append(
            {"buffer": 0, "byteOffset": dest, "byteLength": raw.nbytes, "target": 34962}
        )
        accessors = self.tree["accessors"]
        primitive["attributes"][key] = len(accessors)
        accessors.append(
            {
                "componentType": 5126,
                "type": "VEC3",
                "count": len(raw),
                "bufferView": len(views) - 1,
                "byteOffset": 0,
                "min": raw.min(axis=0).tolist(),
                "max": raw.max(axis=0).tolist(),
            }
        )

    def replace(self, name, source, elevation_delta):
        if not name.endswith("_building") or not np.any(elevation_delta):
            return
        node = self.nodes[name]
        mesh = self.tree["meshes"][node["mesh"]]
        if len(mesh["primitives"]) != 1 or mesh["name"] != name:
            raise ValueError("Research writer requires one named primitive per shell")
        prim = mesh["primitives"][0]
        attrs = prim["attributes"]
        pos = self.tree["accessors"][attrs["POSITION"]]
        view = self.tree["bufferViews"][pos["bufferView"]]
        if (
            pos["componentType"] != 5126
            or pos["type"] != "VEC3"
            or "byteStride" in view
            or "TANGENT" in attrs
        ):
            raise ValueError("Unsupported shell geometry stream")
        offset = view.get("byteOffset", 0) + pos.get("byteOffset", 0)
        before = (
            np.frombuffer(
                self.binary, dtype="<f4", count=pos["count"] * 3, offset=offset
            )
            .reshape(-1, 3)
            .copy()
        )
        if not np.array_equal(before, source.vertices):
            raise ValueError(f"Vertices in {name} differ from the original accessor")
        vertices = before.copy()
        vertices[:, 1] += elevation_delta
        updated = trimesh.Trimesh(vertices, source.faces, process=False)
        self._append_vec3(prim, "POSITION", vertices)
        self._append_vec3(prim, "NORMAL", updated.vertex_normals)

    def write(self, path):
        self.tree["buffers"][0]["byteLength"] = len(self.binary)
        text = json.dumps(self.tree, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 4)
        total = 28 + len(text) + len(self.binary)
        with path.open("wb") as f:
            f.write(struct.pack("<4sIII4s", b"glTF", 2, total, len(text), b"JSON"))
            f.write(text)
            f.write(struct.pack("<I4s", len(self.binary), b"BIN\x00"))
            f.write(self.binary)
