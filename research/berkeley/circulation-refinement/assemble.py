"""Rebuild closed, textured campus terrain with the tested local patches."""

import argparse
import hashlib
import json
from pathlib import Path
from runpy import run_path

import numpy as np
import trimesh
from trimesh.visual.texture import TextureVisuals

from worldblox.export import MAX_TRIANGLES, write_json
from worldblox.grid import Grid
from worldblox.terrain import TerrainFaces

# Use the binary-preserving glTF reader, writer and content-signature implementation
# already used to insert the landmark. Whole-scene Trimesh export drops tangents.
GLB_TOOLS = run_path(
    str(Path(__file__).resolve().parents[1] / "south-hall" / "place_in_campus.py")
)


def append_accessor(tree, binary, values, kind):
    indices = kind == "SCALAR"
    values = np.ascontiguousarray(values, dtype="<u4" if indices else "<f4")
    binary.extend(b"\0" * (-len(binary) % 4))
    views = tree["bufferViews"]
    views.append(
        {
            "buffer": 0,
            "byteOffset": len(binary),
            "byteLength": values.nbytes,
            "target": 34963 if indices else 34962,
        }
    )
    binary.extend(values.tobytes())
    accessors = tree["accessors"]
    accessors.append(
        {
            "componentType": 5125 if indices else 5126,
            "type": kind,
            "count": len(values),
            "bufferView": len(views) - 1,
            "min": np.atleast_1d(values.min(axis=0)).tolist(),
            "max": np.atleast_1d(values.max(axis=0)).tolist(),
        }
    )
    return len(accessors) - 1


def replace_ground(tree, binary, node, mesh):
    meshdef = tree["meshes"][node["mesh"]]
    if len(meshdef["primitives"]) != 1:
        raise ValueError("Expected a single terrain primitive")
    prim = meshdef["primitives"][0]
    if set(prim["attributes"]) != {"POSITION", "NORMAL", "TEXCOORD_0"}:
        raise ValueError("Unsupported terrain attributes")
    uv = mesh.visual.uv.copy()
    uv[:, 1] = 1 - uv[:, 1]  # Native glTF V coordinates start at the top.
    for attr, value, kind in (
        ("POSITION", mesh.vertices, "VEC3"),
        ("NORMAL", mesh.vertex_normals, "VEC3"),
        ("TEXCOORD_0", uv, "VEC2"),
    ):
        prim["attributes"][attr] = append_accessor(tree, binary, value, kind)
    prim["indices"] = append_accessor(tree, binary, mesh.faces.ravel(), "SCALAR")


def verify_original_assets(source, output):
    read = GLB_TOOLS["read_glb"]
    old, new = read(source), read(output)
    before, after = old[0], new[0]
    if new[1][: len(old[1])] != old[1]:
        raise ValueError("Original binary bytes changed")
    for key in set(before) - {"buffers", "meshes", "accessors", "bufferViews"}:
        if before[key] != after[key]:
            raise ValueError(f"Original scene metadata changed: {key}")
    for key in ("accessors", "bufferViews"):
        if after[key][: len(before[key])] != before[key]:
            raise ValueError(f"Original {key} altered")
    signature = GLB_TOOLS["scene_signatures"]
    old_nodes, new_nodes = signature(old), signature(new)
    preserved = {}
    for n in before["nodes"]:
        name, idx = n["name"], n["mesh"]
        if not np.array_equal(old_nodes[name][1], new_nodes[name][1]):
            raise ValueError(f"World transform changed for {name}")
        p0, p1 = [x["meshes"][idx]["primitives"][0] for x in (before, after)]
        if p0.get("material") != p1.get("material"):
            raise ValueError(f"Material changed for {name}")
        if not name.endswith("_ground"):
            if old_nodes[name][0] != new_nodes[name][0]:
                raise ValueError(
                    f"Nonterrain attributes or material changed for {name}"
                )
            preserved[name] = new_nodes[name][0]

    def tangents(tree):
        return sum(
            "TANGENT" in p["attributes"]
            for m in tree["meshes"]
            for p in m["primitives"]
        )

    if tangents(before) != tangents(after):
        raise ValueError("Explicit tangent count changed")
    return {
        "unchanged_nonterrain_recursive_node_signatures": len(preserved),
        "nonterrain_signature_table_sha256": hashlib.sha256(
            json.dumps(preserved, sort_keys=True).encode()
        ).hexdigest(),
        "original_binary_prefix_preserved_bytes": len(old[1]),
        "original_materials_preserved": len(before.get("materials", [])),
        "original_images_preserved": len(before.get("images", [])),
        "explicit_tangent_primitives_before": tangents(before),
        "explicit_tangent_primitives_after": tangents(after),
    }


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def compact_top(patch, field):
    """Remove unchanged interior subdivisions and retain vertices needed by neighbors."""
    xyz = patch.vertices
    xy = xyz[:, [0, 2]]
    scaled = (xy - field.origin) / field.spacing
    modified = np.abs(field.height(xy) - xyz[:, 1]) > 0.0001
    station = scaled[patch.faces].mean(axis=1)
    cell = np.clip(station.astype(int), 0, field.cells - 1)
    cx, cz = field.cells
    parent = cell[:, 0] + cell[:, 1] * cx + ((station - cell).sum(axis=1) > 1) * cx * cz
    changed = np.unique(parent[np.any(modified[patch.faces], axis=1)])
    keep_faces = np.isin(parent, changed)
    required = np.all(np.abs(scaled - np.rint(scaled)) < 0.0001, axis=1)
    required |= np.any(
        (np.abs(scaled) < 0.0001) | (np.abs(scaled - field.cells) < 0.0001), axis=1
    )
    required[patch.faces[keep_faces].ravel()] = True
    extra, grouped = [], [patch.faces[keep_faces]]
    order = np.argsort(parent[~keep_faces], kind="stable")
    unused = np.flatnonzero(~keep_faces)[order]
    bins = np.flatnonzero(np.diff(parent[unused])) + 1
    for subset in np.split(unused, bins):
        if not len(subset):
            continue
        faces = patch.faces[subset]
        if len(faces) == 1:
            grouped.append(faces)
            continue
        edges = np.stack([faces, np.roll(faces, -1, axis=1)], axis=-1).reshape(-1, 2)
        edges, count = np.unique(np.sort(edges), axis=0, return_counts=True)
        rim = np.unique(edges[count == 1])
        rim = rim[required[rim]]
        center = xy[rim].mean(axis=0)
        d = xy[rim] - center
        rim = rim[np.argsort(-np.arctan2(d[:, 1], d[:, 0]))]
        if len(rim) == 3:
            grouped.append(rim[None, :])
            continue
        if len(rim) < 3:
            raise ValueError("A coarse triangle lost its corners")
        center_index = len(xyz) + len(extra)
        extra.append([center[0], field.height(center[None, :])[0], center[1]])
        grouped.append(
            np.column_stack([np.full(len(rim), center_index), rim, np.roll(rim, -1)])
        )
    vertices = np.vstack([xyz, extra]) if extra else xyz
    result = trimesh.Trimesh(vertices, np.vstack(grouped), process=False)
    result.remove_unreferenced_vertices()
    if np.min(result.face_normals[:, 1]) <= 0:
        raise ValueError("Compacted top has a degenerate or inverted face")
    return result


def textured_solid(patch, tile, datum, original):
    top = patch.vertices.copy() - np.array([tile.bounds[0], datum, tile.bounds[1]])
    faces = patch.faces
    edges = np.stack([faces, np.roll(faces, -1, axis=1)], axis=-1).reshape(-1, 2)
    _, first, count = np.unique(
        np.sort(edges), axis=0, return_index=True, return_counts=True
    )
    left, right = edges[first[count == 1]].T
    n = len(top)
    side = np.vstack(
        [
            np.column_stack([right, left, left + n]),
            np.column_stack([right, left + n, right + n]),
        ]
    )
    mesh = trimesh.Trimesh(
        np.vstack((top, top - [0, 2, 0])),
        np.vstack((faces, faces[:, ::-1] + n, side)),
        process=False,
    )
    if (
        not mesh.is_watertight
        or not mesh.is_winding_consistent
        or not mesh.is_volume
        or len(mesh.faces) > MAX_TRIANGLES
    ):
        raise ValueError(
            f"Invalid closed terrain tile {tile.key}: {len(mesh.faces)} faces"
        )
    span = np.array(tile.bounds[2:]) - tile.bounds[:2]
    uv = np.column_stack([top[:, 0] / span[0], 1 - top[:, 2] / span[1]])
    mesh.visual = TextureVisuals(
        uv=np.vstack([uv, uv]), material=original.visual.material
    )
    return mesh


def assemble(build, tops, evaluation, output):
    manifest = json.loads((build / "manifest.json").read_text())
    receipt = json.loads(evaluation.read_text())
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    path = build / manifest["assembly"]
    if (build / "with-south-hall.json").exists():
        path = build / "with-south-hall.glb"
    if file_hash(path) != receipt["assembly_sha256"]:
        raise ValueError("Height patch evaluation is for a different assembly")
    scene = trimesh.load(path, force="scene", process=False)
    size = len(scene.graph.nodes_geometry)
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    tree, raw = GLB_TOOLS["read_glb"](path, receipt["assembly_sha256"])
    binary = bytearray(raw)
    nodes = {n["name"]: n for n in tree["nodes"]}
    triangles = []
    for tile in grid.tiles():
        name = tile.key + "_ground"
        matrix, geom = scene.graph[name]
        expected = np.eye(4)
        expected[:3, 3] = np.array([tile.bounds[0], origin[1], tile.bounds[1]]) - origin
        if not np.allclose(matrix, expected, rtol=0, atol=1e-5):
            raise ValueError(f"Unexpected tile transform {tile.key}")
        base = scene.geometry[geom]
        patch = trimesh.load(
            tops / (tile.key + "-clearance_guard.glb"), force="mesh", process=False
        )
        field = TerrainFaces(
            tile.bounds, np.load(build / "terrain" / (tile.key + ".npy"))
        )
        top = compact_top(patch, field)
        updated = textured_solid(top, tile, origin[1], base)
        replace_ground(tree, binary, nodes[name], updated)
        triangles.append(
            [len(base.faces), len(updated.faces), len(patch.faces), len(top.faces)]
        )
    tree["buffers"][0]["byteLength"] = len(binary)
    temporary = output.with_suffix(".partial")
    temporary.write_bytes(GLB_TOOLS["wire_glb"](tree, binary))
    preserved = verify_original_assets(path, temporary)
    temporary.replace(output)
    digest = file_hash(output)
    table = np.asarray(triangles)
    return {
        "source_sha256": receipt["assembly_sha256"],
        "patch_evaluation_sha256": file_hash(evaluation),
        "assembly_sha256": digest,
        "nodes": size,
        **preserved,
        "released_solid_ground_triangles": int(table[:, 0].sum()),
        "candidate_solid_ground_triangles": int(table[:, 1].sum()),
        "candidate_largest_solid_tile": int(table[:, 1].max()),
        "original_candidate_top_triangles": int(table[:, 2].sum()),
        "compacted_candidate_top_triangles": int(table[:, 3].sum()),
        "rebuilt_closed_textured_tiles": len(table),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("tops", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(
        args.output.with_suffix(".json"),
        assemble(args.build, args.tops, args.evaluation, args.output),
    )
